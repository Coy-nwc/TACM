"""utils.py

Utility functions for tokenization, generation, evaluation metrics, and loss.
"""

import functools
from typing import Optional, Tuple, Dict, Any, List

import torch
import torch.nn.functional as F

from config import (
    DEVICE,
    DTYPE,
    TRAIN_PROBE_MAX_REFS,
)
from data_generator import extract_slot_value

print = functools.partial(print, flush=True)


def build_evidence_prefix(evidence_text: str) -> str:
    evidence_text = (evidence_text or '').strip()
    if not evidence_text:
        return ''
    return f'[관련 과거 증거]\n{evidence_text}\n[현재 질문]\n'

def build_response_loss_mask(tokenizer, prompt: str, response: str, evidence_text: str = '') -> Tuple[torch.Tensor, torch.Tensor]:
    prefix = build_evidence_prefix(evidence_text)
    full_text = prefix + prompt + response
    prompt_text = prefix + prompt
    full_ids = tokenizer(full_text, return_tensors='pt', add_special_tokens=False)['input_ids']
    prompt_ids = tokenizer(prompt_text, return_tensors='pt', add_special_tokens=False)['input_ids']
    loss_mask = torch.zeros_like(full_ids)
    prompt_len = prompt_ids.size(1)
    loss_mask[:, prompt_len:] = 1
    return full_ids.to(DEVICE), loss_mask.to(DEVICE)




def count_tokens(tokenizer, text: str) -> int:
    text = text or ''
    ids = tokenizer(
        text,
        return_tensors='pt',
        add_special_tokens=False,
    )['input_ids']
    return int(ids.size(1))

def build_fixed_probe_refs(convs, max_refs=TRAIN_PROBE_MAX_REFS):
    refs = []
    for ci, conv in enumerate(convs):
        for ti, turn in enumerate(conv):
            if turn.is_reference:
                refs.append((ci, ti))
                if len(refs) >= max_refs:
                    return refs
    return refs


def compute_positive_stats_from_dbg(dbg, weights, gold_response):
    gold_v = extract_slot_value(gold_response)
    if gold_v is None:
        return {'evidence_hit': 0.0, 'top1_positive': 0.0, 'positive_mass': 0.0, 'has_gold': 0.0}
    evidence_text = dbg.get('evidence_text') or ''
    evidence_hit = 1.0 if gold_v in evidence_text else 0.0
    raw_turns = dbg.get('raw_turns') or []
    pos_idx = []
    for i, seg_turns in enumerate(raw_turns):
        joined = chr(10).join(seg_turns)
        if gold_v in joined:
            pos_idx.append(i)
    if not pos_idx:
        return {'evidence_hit': evidence_hit, 'top1_positive': 0.0, 'positive_mass': 0.0, 'has_gold': 0.0}
    top1_positive = 0.0
    if dbg.get('top_idx') is not None:
        top1_idx = int(dbg['top_idx'][0, 0].item())
        if top1_idx in pos_idx:
            top1_positive = 1.0
    positive_mass = 0.0
    if weights is not None:
        positive_mass = float(weights[:, pos_idx].sum(dim=-1).mean().item())
    return {'evidence_hit': evidence_hit, 'top1_positive': top1_positive, 'positive_mass': positive_mass, 'has_gold': 1.0}


def tokenize_text(tokenizer, text: str) -> torch.Tensor:
    return tokenizer(
        text,
        return_tensors='pt',
        add_special_tokens=False,
    )['input_ids'].to(DEVICE)


@torch.no_grad()
def encode_turn_vector(model, tokenizer, text: str) -> torch.Tensor:
    ids = tokenize_text(tokenizer, text)
    attention_mask = torch.ones_like(ids, device=ids.device)
    return model.encode_text(ids, attention_mask=attention_mask)

@torch.no_grad()
def greedy_generate(
        model,
        tokenizer,
        prompt: str,
        flow_vec: Optional[torch.Tensor],
        detail_vec: Optional[torch.Tensor],
        evidence_text: str = '',
        max_new_tokens: int = 32,
) -> str:
    prefix = build_evidence_prefix(evidence_text)
    input_ids = tokenize_text(tokenizer, prefix + prompt)
    current = input_ids
    for _ in range(max_new_tokens):
        attention_mask = torch.ones_like(current, device=current.device)
        outputs = model(
            current,
            attention_mask=attention_mask,
            flow_vec=flow_vec,
            detail_vec=detail_vec,
        )
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if tokenizer.eos_token_id is not None and next_token.item() == tokenizer.eos_token_id:
            break
        current = torch.cat([current, next_token], dim=-1)
    gen_ids = current[:, input_ids.size(1):]
    return tokenizer.decode(gen_ids[0], skip_special_tokens=True)

@torch.no_grad()
def greedy_generate_base(model, tokenizer, prompt: str, max_new_tokens: int = 32) -> str:
    input_ids = tokenize_text(tokenizer, prompt)
    current = input_ids
    for _ in range(max_new_tokens):
        attention_mask = torch.ones_like(current, device=current.device)
        logits = model(current, attention_mask=attention_mask, use_cache=False).logits
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if tokenizer.eos_token_id is not None and next_token.item() == tokenizer.eos_token_id:
            break
        current = torch.cat([current, next_token], dim=-1)
    gen_ids = current[:, input_ids.size(1):]
    return tokenizer.decode(gen_ids[0], skip_special_tokens=True)

@torch.no_grad()
def print_segment_cluster_view(memory, topk: int = 2):
    ctx_bank, mass_bank, debug_turns, raw_turns = memory.encode_segments(device=DEVICE, dtype=DTYPE)
    if ctx_bank is None or ctx_bank.size(0) < 2:
        print('ClusterView: 세그먼트 부족')
        return

    norm_ctx = F.normalize(ctx_bank, dim=-1)
    sim = norm_ctx @ norm_ctx.transpose(0, 1)
    n = sim.size(0)
    eye = torch.eye(n, device=sim.device, dtype=torch.bool)

    print('ClusterView:')
    for i in range(n):
        row = sim[i].masked_fill(eye[i], -1e9)
        k = min(topk, n - 1)
        vals, idxs = torch.topk(row, k=k, dim=-1)

        head = ' || '.join(debug_turns[i][:2]) if debug_turns[i] else '(empty)'
        mass = float(mass_bank[0, i].item())
        print(f'  seg{i:02d} mass={mass:.4f} self={head}')
        for rank, (j, v) in enumerate(zip(idxs.tolist(), vals.tolist()), start=1):
            neigh = ' || '.join(debug_turns[j][:2]) if debug_turns[j] else '(empty)'
            print(f'    nn{rank}: seg{j:02d} sim={v:.4f} text={neigh}')

def exact_value_hit(gold: str, pred: str) -> Tuple[bool, Optional[str], Optional[str]]:
    gold_v = extract_slot_value(gold)
    pred_v = extract_slot_value(pred)
    return (gold_v is not None and gold_v == pred_v), gold_v, pred_v

def build_retrieval_aux_loss(weights: Optional[torch.Tensor], dbg: Dict[str, Any], gold_response: str) -> Optional[torch.Tensor]:
    if weights is None:
        return None
    gold_v = extract_slot_value(gold_response)
    if gold_v is None:
        return None

    raw_turns = dbg.get('raw_turns') or []
    if not raw_turns:
        return None

    pos_idx = []
    for i, seg_turns in enumerate(raw_turns):
        joined = '\n'.join(seg_turns)
        if gold_v in joined:
            pos_idx.append(i)

    if not pos_idx:
        return None

    pos_prob = weights[:, pos_idx].sum(dim=-1).clamp_min(1e-6)
    return -torch.log(pos_prob).mean()
