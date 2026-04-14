"""flow_memory.py

FlowMemory: trajectory-addressed segment memory with raw evidence retrieval.
"""

from typing import List, Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    SEG_COMMIT_THRESHOLD,
    SEG_MIN_SEGMENT_LEN,
    SEG_CTX_WINDOW,
    SEG_CTX_LAYERS,
    SEG_CTX_HEADS,
    SEG_CTX_DROPOUT,
    SEG_VAR_REG,
    SEG_COMPAT_AUX_WEIGHT,
    SEG_RETR_SCORE_SCALE,
    POC_NO_EVIDENCE_CLIP,
    TOPK_SEGMENTS,
    EVIDENCE_MAX_TURNS,
    EVIDENCE_MAX_CHARS,
    EXCLUDE_REFERENCE_TURNS,
)
from data_generator import short_text, extract_slot_value


class FlowMemory(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            max_bank_segments: int = 512,
            commit_threshold: float = SEG_COMMIT_THRESHOLD,
            min_segment_len: int = SEG_MIN_SEGMENT_LEN,
            topk_segments: int = TOPK_SEGMENTS,
            evidence_max_turns: int = EVIDENCE_MAX_TURNS,
            evidence_max_chars: int = EVIDENCE_MAX_CHARS,
            exclude_reference_turns: bool = EXCLUDE_REFERENCE_TURNS,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_bank_segments = max_bank_segments
        self.commit_threshold = commit_threshold
        self.min_segment_len = min_segment_len
        self.topk_segments = topk_segments
        self.evidence_max_turns = evidence_max_turns
        self.evidence_max_chars = evidence_max_chars
        self.exclude_reference_turns = exclude_reference_turns

        self.ctx_window = SEG_CTX_WINDOW

        self.turn_input_proj = nn.Linear(hidden_size, hidden_size)
        self.turn_pos_emb = nn.Embedding(self.ctx_window, hidden_size)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=SEG_CTX_HEADS,
            dim_feedforward=hidden_size * 4,
            dropout=SEG_CTX_DROPOUT,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.boundary_encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=SEG_CTX_LAYERS,
        )

        self.turn_norm = nn.LayerNorm(hidden_size)
        self.ctx_norm = nn.LayerNorm(hidden_size)

        self.traj_proj = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.ctx_seed = nn.Linear(hidden_size, hidden_size)
        self.ctx_update = nn.GRUCell(hidden_size, hidden_size)

        self.attach_head = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )
        self.new_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)

        self.clear()

    def clear(self):
        self.closed_segments: List[torch.Tensor] = []
        self.closed_masses: List[torch.Tensor] = []
        self.closed_debug_turns: List[List[str]] = []
        self.closed_raw_turns: List[List[str]] = []

        self.open_hidden: Optional[torch.Tensor] = None
        self.open_mass: Optional[torch.Tensor] = None
        self.open_debug_turns: List[str] = []
        self.open_raw_turns: List[str] = []
        self.prev_turn: Optional[torch.Tensor] = None

        self.boundary_probs: List[float] = []
        self.boundary_tensors: List[torch.Tensor] = []
        self.committed_segment_lengths: List[int] = []
        self.commit_flags: List[float] = []
        self.compat_losses: List[torch.Tensor] = []
        self.open_last_topic: str = ''
        self.open_last_value: str = ''

        self.recent_turn_vecs: List[torch.Tensor] = []
        self.last_closed_hidden: Optional[torch.Tensor] = None

    def _trim_bank(self):
        while len(self.closed_segments) > self.max_bank_segments:
            self.closed_segments.pop(0)
            self.closed_masses.pop(0)
            self.closed_debug_turns.pop(0)
            self.closed_raw_turns.pop(0)

    def _commit_open(self):
        if self.open_hidden is None:
            return
        self.closed_segments.append(self.ctx_norm(self.open_hidden))
        self.closed_masses.append(self.open_mass.clamp_min(1e-6))
        self.closed_debug_turns.append(list(self.open_debug_turns))
        self.closed_raw_turns.append(list(self.open_raw_turns))
        self.committed_segment_lengths.append(len(self.open_raw_turns))
        self._trim_bank()
        self.last_closed_hidden = self.closed_segments[-1]



    def _base_topic(self, topic: str) -> str:
        topic = topic or ''
        for suffix in ('수정', '재진입', '비교', '최초참조', '최신참조'):
            topic = topic.replace(suffix, '')
        return topic

    def _slot_value(self, raw_text: str) -> str:
        v = extract_slot_value(raw_text or '')
        return v or ''

    def _is_info_topic(self, topic: str) -> bool:
        return topic not in {'', '인사', '잡담', '메타'}

    def _encode_recent_sequence(self, seq_vecs: List[torch.Tensor]) -> torch.Tensor:
        seq = torch.stack(seq_vecs[-self.ctx_window:], dim=0).unsqueeze(0)  # [1, T, H]
        seq = self.turn_input_proj(seq)

        pos_ids = torch.arange(seq.size(1), device=seq.device)
        seq = seq + self.turn_pos_emb(pos_ids).unsqueeze(0)

        enc = self.boundary_encoder(seq)  # [1, T, H]
        return enc.squeeze(0)  # [T, H]

    def _semantic_step(
            self,
            recent_seq: List[torch.Tensor],
            open_state: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        ctx_seq = self._encode_recent_sequence(recent_seq)
        cur_ctx = ctx_seq[-1]
        prev_ctx = ctx_seq[-2] if ctx_seq.size(0) > 1 else torch.zeros_like(cur_ctx)
        drift = cur_ctx - prev_ctx

        traj_in = torch.cat([prev_ctx, cur_ctx, drift], dim=-1)
        traj_vec = self.ctx_norm(self.traj_proj(traj_in))

        if open_state is None:
            return traj_vec, None, None

        attach_feat = torch.cat(
            [
                traj_vec,
                open_state,
                torch.abs(traj_vec - open_state),
                traj_vec * open_state,
                ],
            dim=-1,
        )
        attach_logit = self.attach_head(attach_feat).squeeze(-1)
        new_logit = self.new_head(traj_vec).squeeze(-1)

        logits = torch.stack([attach_logit, new_logit], dim=-1)
        probs = F.softmax(logits, dim=-1)
        p_attach = probs[..., 0]
        p_new = probs[..., 1]
        return traj_vec, p_attach, p_new


    def observe_turn(
            self,
            turn_vec: torch.Tensor,
            raw_text: Optional[str] = None,
            is_reference: bool = False,
            topic_tag: Optional[str] = None,
    ):
        if is_reference and self.exclude_reference_turns:
            return

        x = turn_vec.squeeze(0).to(dtype=torch.float32)
        x = self.turn_norm(x)

        raw = (raw_text or '').strip()
        dbg = short_text(raw)
        base_topic = self._base_topic(topic_tag or '')
        cur_value = self._slot_value(raw)

        if self.open_hidden is None:
            recent_seq = list(self.recent_turn_vecs) + [x]
            traj_vec, _, _ = self._semantic_step(recent_seq, None)
            self.open_hidden = self.ctx_norm(self.ctx_seed(traj_vec))
            self.open_mass = x.new_tensor(1.0)
            self.prev_turn = x
            self.open_debug_turns = [dbg]
            self.open_raw_turns = [raw]
            self.recent_turn_vecs.append(x)
            self.open_last_topic = base_topic if self._is_info_topic(base_topic) else ''
            self.open_last_value = cur_value
            return

        prev_hidden = self.open_hidden
        prev_mass = self.open_mass
        prev_debug_turns = list(self.open_debug_turns)
        prev_raw_turns = list(self.open_raw_turns)

        recent_seq = list(self.recent_turn_vecs) + [x]
        traj_vec, p_attach, p_new = self._semantic_step(recent_seq, prev_hidden)

        self.boundary_tensors.append(p_new)
        self.boundary_probs.append(float(p_new.detach().item()))

        do_commit = (
                p_new.detach().item() > p_attach.detach().item()
                and len(prev_raw_turns) >= self.min_segment_len
        )
        self.commit_flags.append(1.0 if do_commit else 0.0)

        prev_topic = self.open_last_topic
        prev_value = self.open_last_value

        if self._is_info_topic(base_topic) and self._is_info_topic(prev_topic):
            weak_new = (
                    base_topic != prev_topic
                    or (
                            base_topic == prev_topic
                            and cur_value
                            and prev_value
                            and cur_value != prev_value
                    )
            )
            target = p_new.new_tensor(1.0 if weak_new else 0.0)
            self.compat_losses.append(
                F.binary_cross_entropy(
                    p_new.clamp(1e-6, 1.0 - 1e-6),
                    target,
                )
            )

        if do_commit:
            self.closed_segments.append(self.ctx_norm(prev_hidden))
            self.closed_masses.append(prev_mass.clamp_min(1e-6))
            self.closed_debug_turns.append(prev_debug_turns)
            self.closed_raw_turns.append(prev_raw_turns)
            self.committed_segment_lengths.append(len(prev_raw_turns))
            self._trim_bank()
            self.last_closed_hidden = self.closed_segments[-1]

            self.open_hidden = self.ctx_norm(self.ctx_seed(traj_vec))
            self.open_mass = x.new_tensor(1.0)
            self.open_debug_turns = [dbg]
            self.open_raw_turns = [raw]
        else:
            updated = self.ctx_update(
                traj_vec.unsqueeze(0),
                prev_hidden.unsqueeze(0),
            ).squeeze(0)
            self.open_hidden = self.ctx_norm(updated)
            self.open_mass = prev_mass + x.new_tensor(1.0)
            self.open_debug_turns = prev_debug_turns + [dbg]
            self.open_raw_turns = prev_raw_turns + [raw]

        self.prev_turn = x
        self.recent_turn_vecs.append(x)

        self.open_last_topic = base_topic if self._is_info_topic(base_topic) else prev_topic
        self.open_last_value = cur_value if cur_value else prev_value


    def commit(self):
        self._commit_open()
        self.open_hidden = None
        self.open_mass = None
        self.open_debug_turns = []
        self.open_raw_turns = []
        self.prev_turn = None

    def _all_segments(self):
        segs = list(self.closed_segments)
        masses = list(self.closed_masses)
        debug_turns = list(self.closed_debug_turns)
        raw_turns = list(self.closed_raw_turns)

        if self.open_hidden is not None and self.open_raw_turns:
            segs.append(self.ctx_norm(self.open_hidden))
            masses.append(self.open_mass.clamp_min(1e-6))
            debug_turns.append(list(self.open_debug_turns))
            raw_turns.append(list(self.open_raw_turns))

        return segs, masses, debug_turns, raw_turns

    def encode_segments(
            self,
            device: str,
            dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[List[str]], List[List[str]]]:
        segs, masses, debug_turns, raw_turns = self._all_segments()
        if not segs:
            return None, None, debug_turns, raw_turns

        ctx_bank = torch.stack(segs, dim=0).to(device=device, dtype=dtype)
        ctx_bank = self.ctx_norm(ctx_bank)

        mass_bank = torch.stack(
            [m if m.dim() == 0 else m.squeeze() for m in masses],
            dim=0,
        ).to(device=device, dtype=dtype)
        mass_bank = mass_bank.unsqueeze(0)

        return ctx_bank, mass_bank, debug_turns, raw_turns

    def build_evidence_text(self, selected_raw_turns: List[List[str]]) -> str:
        if not selected_raw_turns:
            return ''

        if POC_NO_EVIDENCE_CLIP:
            lines = []
            for seg_idx, raw_turns in enumerate(selected_raw_turns, start=1):
                for t in raw_turns:
                    if not t:
                        continue
                    t = t.strip()
                    if not t:
                        continue
                    lines.append(f'[evidence seg{seg_idx}] {t}')
            return chr(10).join(lines)

        lines = []
        total_chars = 0
        total_turns = 0
        for seg_idx, raw_turns in enumerate(selected_raw_turns, start=1):
            for t in raw_turns:
                if not t:
                    continue
                t = t.strip()
                if not t:
                    continue
                line = f'[evidence seg{seg_idx}] {t}'
                if total_chars + len(line) + 1 > self.evidence_max_chars:
                    return chr(10).join(lines)
                lines.append(line)
                total_chars += len(line) + 1
                total_turns += 1
                if total_turns >= self.evidence_max_turns:
                    return chr(10).join(lines)
        return chr(10).join(lines)



    def retrieve(
            self,
            query_vec: torch.Tensor,
            device: str,
            dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, str, Optional[torch.Tensor], Dict[str, Any]]:
        ctx_bank, mass_bank, debug_turns, raw_turns = self.encode_segments(device=device, dtype=dtype)
        if ctx_bank is None:
            zeros = torch.zeros(query_vec.shape[0], self.hidden_size, device=device, dtype=dtype)
            dbg = {
                'top_idx': None,
                'top_vals': None,
                'debug_turns': [],
                'raw_turns': [],
                'masses': None,
                'top1_margin': None,
                'evidence_text': '',
            }
            return zeros, '', None, dbg

        q = F.normalize(self.q_proj(query_vec), dim=-1)
        k = F.normalize(self.k_proj(ctx_bank), dim=-1)
        v = self.v_proj(ctx_bank)

        scores = SEG_RETR_SCORE_SCALE * torch.matmul(q, k.transpose(0, 1))
        weights = F.softmax(scores, dim=-1)
        retrieved = torch.matmul(weights, v)

        topk = min(self.topk_segments, weights.size(-1))
        top_vals, top_idx = torch.topk(weights, k=topk, dim=-1)

        top_debug_turns = [debug_turns[int(i)] for i in top_idx[0].tolist()]
        top_raw_turns = [raw_turns[int(i)] for i in top_idx[0].tolist()]
        evidence_text = self.build_evidence_text(top_raw_turns)

        top1_margin = None
        if topk >= 2:
            top1_margin = float((top_vals[0, 0] - top_vals[0, 1]).detach().item())

        dbg = {
            'top_idx': top_idx.detach().cpu(),
            'top_vals': top_vals.detach().cpu(),
            'debug_turns': debug_turns,
            'raw_turns': raw_turns,
            'top_debug_turns': top_debug_turns,
            'top_raw_turns': top_raw_turns,
            'masses': mass_bank.detach().cpu(),
            'top1_margin': top1_margin,
            'evidence_text': evidence_text,
        }
        return retrieved, evidence_text, weights, dbg

    def regularization_loss(
            self,
            var_reg: float = SEG_VAR_REG,
    ) -> torch.Tensor:
        base = next(self.parameters()).new_tensor(0.0)

        if len(self.boundary_tensors) >= 2:
            p = torch.stack(self.boundary_tensors)
            var_bonus = -p.var(unbiased=False)
            base = base + var_reg * var_bonus

        if self.compat_losses:
            base = base + SEG_COMPAT_AUX_WEIGHT * torch.stack(self.compat_losses).mean()

        return base

    @torch.no_grad()
    def diagnostics(self, device: str, dtype: torch.dtype) -> Dict[str, Any]:
        ctx_bank, mass_bank, debug_turns, raw_turns = self.encode_segments(device=device, dtype=dtype)
        if ctx_bank is None:
            return {
                'num_segments': 0,
                'committed_segments': 0,
                'avg_committed_len': 0.0,
                'open_len': 0,
                'boundary_mean': 0.0,
                'boundary_std': 0.0,
                'commit_rate': 0.0,
                'mean_cos_offdiag': 0.0,
                'max_cos_offdiag': 0.0,
                'mean_mass': 0.0,
                'debug_turns': [],
                'raw_turns': [],
            }

        num_segments = ctx_bank.size(0)
        norm_ctx = F.normalize(ctx_bank, dim=-1)
        sim = norm_ctx @ norm_ctx.transpose(0, 1)

        if num_segments > 1:
            eye = torch.eye(num_segments, device=sim.device, dtype=torch.bool)
            offdiag = sim.masked_fill(eye, 0.0)
            mean_cos_offdiag = float(offdiag.sum().item() / (num_segments * (num_segments - 1)))
            max_cos_offdiag = float(offdiag.max().item())
        else:
            mean_cos_offdiag = 0.0
            max_cos_offdiag = 0.0

        boundary_mean = float(sum(self.boundary_probs) / max(len(self.boundary_probs), 1))
        if len(self.boundary_probs) > 1:
            mean_b = boundary_mean
            boundary_std = (
                                   sum((x - mean_b) ** 2 for x in self.boundary_probs) / len(self.boundary_probs)
                           ) ** 0.5
        else:
            boundary_std = 0.0

        mean_mass = float(mass_bank.mean().item()) if mass_bank is not None else 0.0
        avg_committed_len = (
            float(sum(self.committed_segment_lengths) / len(self.committed_segment_lengths))
            if self.committed_segment_lengths else 0.0
        )

        commit_rate = (
            float(sum(self.commit_flags) / len(self.commit_flags))
            if self.commit_flags else 0.0
        )

        return {
            'num_segments': num_segments,
            'committed_segments': len(self.closed_segments),
            'avg_committed_len': avg_committed_len,
            'open_len': len(self.open_raw_turns),
            'boundary_mean': boundary_mean,
            'boundary_std': boundary_std,
            'commit_rate': commit_rate,
            'mean_cos_offdiag': mean_cos_offdiag,
            'max_cos_offdiag': max_cos_offdiag,
            'mean_mass': mean_mass,
            'debug_turns': debug_turns,
            'raw_turns': raw_turns,
        }
