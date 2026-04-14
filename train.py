"""train.py

Training entry point for the TACM PoC.
"""

import copy
import functools
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    DEVICE,
    DTYPE,
    LOG_PATH,
    LR,
    MAX_GEN_TOKENS,
    MODEL_PATH,
    RESET,
    RETRIEVAL_AUX_WEIGHT,
    REF_LOSS_WEIGHT,
    SAVE_DIR,
    SEED,
    SEG_LR_SCALE,
    SEG_WARMUP_EPOCHS,
    TRAIN_EPOCHS,
    TRAIN_PROBE_EVERY,
    TRAIN_PROBE_GEN_EVERY,
    TRAIN_PROBE_MAX_NEW_TOKENS,
    TRAIN_PROBE_MAX_REFS,
)
from data_generator import generate_conversations, generator_diagnostics
from model import FlowToEvidenceGPTNeoXLM
from utils import (
    build_evidence_prefix,
    build_fixed_probe_refs,
    build_response_loss_mask,
    build_retrieval_aux_loss,
    compute_positive_stats_from_dbg,
    count_tokens,
    encode_turn_vector,
    exact_value_hit,
    greedy_generate,
    greedy_generate_base,
)

print = functools.partial(print, flush=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def run_train_probe(model, base_model, tokenizer, probe_convs, probe_refs, run_generation=False, max_new_tokens=TRAIN_PROBE_MAX_NEW_TOKENS):
    model.eval()
    model.base_model.eval()

    eh, tp, pm, vg = 0.0, 0.0, 0.0, 0.0
    ie, fe, tr = 0, 0, 0

    full_hist_tok_sum = 0.0
    inject_tok_sum = 0.0
    evidence_tok_sum = 0.0
    prompt_tok_sum = 0.0
    inject_ratio_sum = 0.0

    for ci, ri in probe_refs:
        conv = probe_convs[ci]
        model.memory.clear()
        ht = ''

        for ti, t in enumerate(conv):
            if ti >= ri:
                break
            ht += t.prompt + t.response + chr(10)
            tv = encode_turn_vector(model, tokenizer, t.prompt + t.response)
            model.memory.observe_turn(
                tv,
                raw_text=t.prompt + t.response,
                is_reference=t.is_reference,
                topic_tag=t.topic,
            )

        tgt = conv[ri]
        model.memory.commit()

        qv = encode_turn_vector(model, tokenizer, tgt.prompt)
        fv, et, w, dbg = model.memory.retrieve(qv, device=DEVICE, dtype=DTYPE)
        dv = model.encode_text_str(tokenizer, et)

        s = compute_positive_stats_from_dbg(dbg, w, tgt.response)
        eh += s['evidence_hit']
        tp += s['top1_positive']
        pm += s['positive_mass']
        vg += s['has_gold']
        tr += 1

        full_hist_text = ht + tgt.prompt
        inject_text = build_evidence_prefix(et) + tgt.prompt

        full_hist_tok = count_tokens(tokenizer, full_hist_text)
        inject_tok = count_tokens(tokenizer, inject_text)
        evidence_tok = count_tokens(tokenizer, et)
        prompt_tok = count_tokens(tokenizer, tgt.prompt)

        full_hist_tok_sum += full_hist_tok
        inject_tok_sum += inject_tok
        evidence_tok_sum += evidence_tok
        prompt_tok_sum += prompt_tok
        inject_ratio_sum += (inject_tok / max(full_hist_tok, 1))

        if run_generation:
            pf = greedy_generate_base(base_model, tokenizer, full_hist_text, max_new_tokens=max_new_tokens)
            pi = greedy_generate(
                model,
                tokenizer,
                tgt.prompt,
                flow_vec=fv,
                detail_vec=dv,
                evidence_text=et,
                max_new_tokens=max_new_tokens,
            )
            io, _, _ = exact_value_hit(tgt.response.strip(), pi)
            fo, _, _ = exact_value_hit(tgt.response.strip(), pf)
            ie += int(io)
            fe += int(fo)

    d = max(vg, 1.0)
    out = {
        'probe_refs': float(tr),
        'evidence_hit_rate': eh / d,
        'top1_positive_rate': tp / d,
        'positive_mass': pm / d,
        'avg_full_hist_tokens': full_hist_tok_sum / max(tr, 1),
        'avg_inject_tokens': inject_tok_sum / max(tr, 1),
        'avg_evidence_tokens': evidence_tok_sum / max(tr, 1),
        'avg_prompt_tokens': prompt_tok_sum / max(tr, 1),
        'avg_inject_ratio': inject_ratio_sum / max(tr, 1),
    }

    if run_generation:
        out['inject_exact_probe'] = ie / max(tr, 1)
        out['fulltx_exact_probe'] = fe / max(tr, 1)

    return out


def train_context_model(model, base_model, tokenizer, train_convs, epochs, probe_convs=None, probe_refs=None):
    main_params = []
    seg_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        SEG_PARAM_PREFIXES = (
            'memory.turn_input_proj',
            'memory.turn_pos_emb',
            'memory.boundary_encoder',
            'memory.traj_proj',
            'memory.ctx_seed',
            'memory.ctx_update',
            'memory.attach_head',
            'memory.new_head',
            'memory.turn_norm',
            'memory.ctx_norm',
        )
        if any(name.startswith(prefix) for prefix in SEG_PARAM_PREFIXES):
            seg_params.append(p)
        else:
            main_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {'params': main_params, 'lr': LR},
            {'params': seg_params, 'lr': LR * SEG_LR_SCALE},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        model.base_model.eval()

        seg_lr = 0.0 if epoch <= SEG_WARMUP_EPOCHS else LR * SEG_LR_SCALE
        optimizer.param_groups[1]['lr'] = seg_lr

        total_loss = 0.0
        total_turns = 0

        epoch_seg_count = 0.0
        epoch_committed = 0.0
        epoch_avg_len = 0.0
        epoch_open_len = 0.0
        epoch_boundary_mean = 0.0
        epoch_commit_rate = 0.0
        epoch_mean_cos = 0.0
        epoch_top1 = 0.0
        epoch_margin = 0.0
        epoch_gate = 0.0
        epoch_flow_gate = 0.0
        epoch_detail_gate = 0.0
        epoch_refs = 0

        for conv in train_convs:
            model.memory.clear()
            optimizer.zero_grad(set_to_none=True)

            conv_loss = None
            conv_turns = 0

            for turn in conv:
                query_vec = encode_turn_vector(model, tokenizer, turn.prompt)

                if turn.is_reference:
                    flow_vec, evidence_text, weights, dbg = model.memory.retrieve(
                        query_vec,
                        device=DEVICE,
                        dtype=DTYPE,
                    )
                    detail_vec = model.encode_text_str(tokenizer, evidence_text)
                    train_evidence_text = evidence_text
                else:
                    flow_vec = None
                    weights = None
                    dbg = {
                        'top_idx': None,
                        'top_vals': None,
                        'debug_turns': [],
                        'raw_turns': [],
                        'top_debug_turns': [],
                        'top_raw_turns': [],
                        'masses': None,
                        'top1_margin': None,
                        'evidence_text': '',
                    }
                    detail_vec = None
                    train_evidence_text = ''

                full_ids, loss_mask = build_response_loss_mask(
                    tokenizer,
                    turn.prompt,
                    turn.response,
                    evidence_text=train_evidence_text,
                )
                attention_mask = torch.ones_like(full_ids, device=full_ids.device)

                outputs = model(
                    input_ids=full_ids,
                    attention_mask=attention_mask,
                    flow_vec=flow_vec,
                    detail_vec=detail_vec,
                    labels=full_ids,
                    loss_mask=loss_mask,
                )

                turn_loss = outputs.loss
                if turn.is_reference:
                    turn_loss = turn_loss * REF_LOSS_WEIGHT
                    aux_loss = build_retrieval_aux_loss(weights, dbg, turn.response)
                    if aux_loss is not None:
                        turn_loss = turn_loss + RETRIEVAL_AUX_WEIGHT * aux_loss

                conv_loss = turn_loss if conv_loss is None else (conv_loss + turn_loss)
                conv_turns += 1

                full_turn_text = turn.prompt + turn.response
                turn_vec = encode_turn_vector(model, tokenizer, full_turn_text)
                model.memory.observe_turn(
                    turn_vec,
                    raw_text=full_turn_text,
                    is_reference=turn.is_reference,
                    topic_tag=turn.topic,
                )

                if turn.is_reference:
                    gate = model.gate_stats()
                    if dbg['top_vals'] is not None:
                        epoch_top1 += float(dbg['top_vals'][0, 0].item())
                    if dbg['top1_margin'] is not None:
                        epoch_margin += float(dbg['top1_margin'])
                    epoch_gate += gate['gate_mean_all']
                    epoch_flow_gate += gate['flow_gate_mean_all']
                    epoch_detail_gate += gate['detail_gate_mean_all']
                    epoch_refs += 1

            model.memory.commit()

            if conv_loss is None:
                continue

            seg_reg = model.memory.regularization_loss()
            conv_loss = conv_loss / max(conv_turns, 1)
            conv_loss = conv_loss + seg_reg

            conv_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()), 1.0)
            optimizer.step()

            total_loss += float(conv_loss.detach().item())
            total_turns += 1

            diag = model.memory.diagnostics(device=DEVICE, dtype=DTYPE)
            epoch_seg_count += diag['num_segments']
            epoch_committed += diag['committed_segments']
            epoch_avg_len += diag['avg_committed_len']
            epoch_open_len += diag['open_len']
            epoch_boundary_mean += diag['boundary_mean']
            epoch_commit_rate += diag['commit_rate']
            epoch_mean_cos += diag['mean_cos_offdiag']

        avg_loss = total_loss / max(total_turns, 1)
        avg_seg_count = epoch_seg_count / max(total_turns, 1)
        avg_committed = epoch_committed / max(total_turns, 1)
        avg_seg_len = epoch_avg_len / max(total_turns, 1)
        avg_open_len = epoch_open_len / max(total_turns, 1)
        avg_boundary_mean = epoch_boundary_mean / max(total_turns, 1)
        avg_commit_rate = epoch_commit_rate / max(total_turns, 1)
        avg_mean_cos = epoch_mean_cos / max(total_turns, 1)
        avg_top1 = epoch_top1 / max(epoch_refs, 1)
        avg_margin = epoch_margin / max(epoch_refs, 1)
        avg_gate = epoch_gate / max(epoch_refs, 1)
        avg_flow_gate = epoch_flow_gate / max(epoch_refs, 1)
        avg_detail_gate = epoch_detail_gate / max(epoch_refs, 1)

        elapsed = time.time() - start
        log_line = (
            f'epoch {epoch:02d}  '
            f'loss={avg_loss:.6f}  '
            f'segs/conv={avg_seg_count:.2f}  '
            f'committed/conv={avg_committed:.2f}  '
            f'avg_seg_len={avg_seg_len:.2f}  '
            f'open_len={avg_open_len:.2f}  '
            f'boundary_mean={avg_boundary_mean:.4f}  '
            f'commit_rate={avg_commit_rate:.4f}  '
            f'cluster_mean_cos={avg_mean_cos:.4f}  '
            f'attn_top1={avg_top1:.4f}  '
            f'attn_margin={avg_margin:.4f}  '
            f'gate_mean={avg_gate:.4f}  '
            f'flow_gate={avg_flow_gate:.4f}  '
            f'detail_gate={avg_detail_gate:.4f}  '
            f'seg_lr={seg_lr:.6f}  '
            f'elapsed={elapsed:.1f}s'
        )
        print(log_line)
        with open(LOG_PATH, 'a', encoding='utf-8') as _lf:
            _lf.write(log_line + chr(10))


        if probe_convs is not None and probe_refs and (epoch % TRAIN_PROBE_EVERY == 0):
            rg = (epoch % TRAIN_PROBE_GEN_EVERY == 0)
            ps = run_train_probe(model=model, base_model=base_model, tokenizer=tokenizer, probe_convs=probe_convs, probe_refs=probe_refs, run_generation=rg, max_new_tokens=TRAIN_PROBE_MAX_NEW_TOKENS)
            pl = (
                f'probe {epoch:02d}  '
                f'refs={int(ps["probe_refs"])}  '
                f'evidence_hit={ps["evidence_hit_rate"]:.4f}  '
                f'top1_positive={ps["top1_positive_rate"]:.4f}  '
                f'positive_mass={ps["positive_mass"]:.4f}  '
                f'full_hist_tok={ps["avg_full_hist_tokens"]:.1f}  '
                f'inject_tok={ps["avg_inject_tokens"]:.1f}  '
                f'evidence_tok={ps["avg_evidence_tokens"]:.1f}  '
                f'prompt_tok={ps["avg_prompt_tokens"]:.1f}  '
                f'inject_ratio={ps["avg_inject_ratio"]:.3f}'
            )
            if rg:
                pl += f'  inject_exact_probe={ps["inject_exact_probe"]:.4f}  fulltx_exact_probe={ps["fulltx_exact_probe"]:.4f}'
            print(pl)
            with open(LOG_PATH, 'a', encoding='utf-8') as _lf:
                _lf.write(pl + chr(10))

        if epoch in (20, 30, 40):
            ckpt_path = os.path.join(SAVE_DIR, f'flow_to_evidence_ep{epoch}.pt')
            torch.save(model.state_dict(), ckpt_path)
            print(f'  체크포인트 저장: {ckpt_path}')


def main() -> None:
    set_seed(SEED)
    os.makedirs(SAVE_DIR, exist_ok=True)
    if RESET and os.path.exists(LOG_PATH):
        os.remove(LOG_PATH)

    print('=' * 90)
    print('Trajectory-Routed Raw-Evidence Memory LLM - train')
    print('=' * 90)

    all_convs = generate_conversations(n=200, seed=SEED)
    print(generator_diagnostics(all_convs))
    train_convs = all_convs[:180]
    test_convs = all_convs[180:]
    probe_refs = build_fixed_probe_refs(test_convs, max_refs=TRAIN_PROBE_MAX_REFS)

    print(f'학습 대화: {len(train_convs)}')
    print(f'평가 대화: {len(test_convs)}')
    print(f'probe refs: {len(probe_refs)}')

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=DTYPE,
    ).to(DEVICE)
    base_model.eval()

    model = FlowToEvidenceGPTNeoXLM(copy.deepcopy(base_model)).to(DEVICE)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'전체 파라미터: {total_params:,}')
    print(f'학습 파라미터: {trainable_params:,}')

    save_path = os.path.join(SAVE_DIR, 'trajectory_routed_raw_evidence_poc.pt')
    if os.path.exists(save_path) and not RESET:
        print('\n체크포인트 로드...')
        model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    else:
        print('\n학습 시작...')
        train_context_model(model, base_model, tokenizer, train_convs, epochs=TRAIN_EPOCHS, probe_convs=test_convs, probe_refs=probe_refs)
        torch.save(model.state_dict(), save_path)
        print(f'저장 완료: {save_path}')


if __name__ == '__main__':
    main()
