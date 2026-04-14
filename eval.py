"""eval.py

Evaluation entry point for the TACM PoC.
"""

import copy
import functools
import io as _io
import contextlib as _ctx
import os
import random
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    DEVICE,
    DTYPE,
    LOG_PATH,
    MAX_GEN_TOKENS,
    MODEL_PATH,
    SAVE_DIR,
    SEED,
)
from data_generator import Turn, generate_conversations, generator_diagnostics
from model import FlowToEvidenceGPTNeoXLM
from utils import (
    build_evidence_prefix,
    count_tokens,
    encode_turn_vector,
    exact_value_hit,
    greedy_generate,
    greedy_generate_base,
    print_segment_cluster_view,
)

print = functools.partial(print, flush=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: FlowToEvidenceGPTNeoXLM, base_model, tokenizer, test_convs: List[List[Turn]]):
    model.eval()
    model.base_model.eval()

    eval_log = open(os.path.join(SAVE_DIR, 'eval_detail_log.txt'), 'w', encoding='utf-8')
    def log_print(*args):
        msg = ' '.join(str(a) for a in args)
        print(msg)
        eval_log.write(msg + chr(10))

    no_ctx_hits = 0
    full_hist_hits = 0
    inject_hits = 0
    total_refs = 0

    for conv_idx, conv in enumerate(test_convs[:8]):
        log_print('\n' + '=' * 110)
        log_print(f'[대화 {conv_idx}]')
        log_print('=' * 110)

        model.memory.clear()
        history_text = ''

        for turn in conv:
            if not turn.is_reference:
                log_print(f'[{turn.topic:8s}] {turn.prompt.splitlines()[0]} -> {turn.response.strip()}')
                history_text += turn.prompt + turn.response + '\n'

                full_turn_text = turn.prompt + turn.response
                turn_vec = encode_turn_vector(model, tokenizer, full_turn_text)
                model.memory.observe_turn(
                    turn_vec,
                    raw_text=full_turn_text,
                    is_reference=turn.is_reference,
                    topic_tag=turn.topic,
                )
                continue

            model.memory.commit()

            total_refs += 1
            query_vec = encode_turn_vector(model, tokenizer, turn.prompt)
            flow_vec, evidence_text, weights, dbg = model.memory.retrieve(
                query_vec,
                device=DEVICE,
                dtype=DTYPE,
            )
            detail_vec = model.encode_text_str(tokenizer, evidence_text)

            pred_no_ctx = greedy_generate(
                model,
                tokenizer,
                turn.prompt,
                flow_vec=None,
                detail_vec=None,
                evidence_text='',
                max_new_tokens=MAX_GEN_TOKENS,
            )
            pred_full_hist = greedy_generate_base(
                base_model,
                tokenizer,
                history_text + turn.prompt,
                max_new_tokens=MAX_GEN_TOKENS,
                )
            pred_inject = greedy_generate(
                model,
                tokenizer,
                turn.prompt,
                flow_vec=flow_vec,
                detail_vec=detail_vec,
                evidence_text=evidence_text,
                max_new_tokens=MAX_GEN_TOKENS,
            )

            gate = model.gate_stats()
            gold = turn.response.strip()

            no_ctx_ok, gold_v, no_ctx_v = exact_value_hit(gold, pred_no_ctx)
            full_ok, _, full_v = exact_value_hit(gold, pred_full_hist)
            inject_ok, _, inject_v = exact_value_hit(gold, pred_inject)

            no_ctx_hits += int(no_ctx_ok)
            full_hist_hits += int(full_ok)
            inject_hits += int(inject_ok)

            diag = model.memory.diagnostics(device=DEVICE, dtype=DTYPE)

            log_print('\nQ:', turn.prompt.splitlines()[0])
            log_print('정답:', gold)
            log_print(f'정답값: {gold_v}')
            log_print(f'NoCtx : {pred_no_ctx or "(빈)"}  [exact={"O" if no_ctx_ok else "X"} value={no_ctx_v}]')
            log_print(f'FullTx: {pred_full_hist or "(빈)"}  [exact={"O" if full_ok else "X"} value={full_v}]')
            log_print(f'Inject: {pred_inject or "(빈)"}  [exact={"O" if inject_ok else "X"} value={inject_v}]')
            log_print(f'EvidenceText: {evidence_text if evidence_text else "(없음)"}')

            log_print(
                f'MemoryDiag: '
                f'segments={diag["num_segments"]}  '
                f'committed={diag["committed_segments"]}  '
                f'avg_seg_len={diag["avg_committed_len"]:.2f}  '
                f'open_len={diag["open_len"]}  '
                f'boundary_mean={diag["boundary_mean"]:.4f}  '
                f'boundary_std={diag["boundary_std"]:.4f}  '
                f'cluster_mean_cos={diag["mean_cos_offdiag"]:.4f}  '
                f'cluster_max_cos={diag["max_cos_offdiag"]:.4f}  '
                f'mean_mass={diag["mean_mass"]:.4f}'
            )

            full_hist_tok = count_tokens(tokenizer, history_text + turn.prompt)
            inject_tok = count_tokens(tokenizer, build_evidence_prefix(evidence_text) + turn.prompt)
            evidence_tok = count_tokens(tokenizer, evidence_text)

            log_print(
                f'TokenDiag: '
                f'full_hist_tok={full_hist_tok}  '
                f'inject_tok={inject_tok}  '
                f'evidence_tok={evidence_tok}  '
                f'inject_ratio={(inject_tok / max(full_hist_tok, 1)):.3f}'
            )

            log_print(
                f'GateDiag: '
                f'gate_all={gate["gate_mean_all"]:.4f}  '
                f'flow_gate={gate["flow_gate_mean_all"]:.4f}  '
                f'detail_gate={gate["detail_gate_mean_all"]:.4f}  '
                f'flow_ctx_norm={gate["flow_ctx_norm_all"]:.4f}  '
                f'detail_ctx_norm={gate["detail_ctx_norm_all"]:.4f}'
            )

            if dbg['top_vals'] is not None:
                log_print('RetrievalTopK:')
                k = dbg['top_vals'].shape[1]
                for rank in range(k):
                    idx = int(dbg['top_idx'][0, rank].item())
                    w = float(dbg['top_vals'][0, rank].item())
                    m = float(dbg['masses'][0, idx].item())
                    txt = ' || '.join(dbg['debug_turns'][idx][:2]) if dbg['debug_turns'][idx] else '(empty)'
                    log_print(f'  top{rank+1}: seg{idx:02d}  w={w:.4f}  mass={m:.4f}  text={txt}')
                if dbg['top1_margin'] is not None:
                    log_print(f'  top1_margin={dbg["top1_margin"]:.4f}')

            _buf = _io.StringIO()
            with _ctx.redirect_stdout(_buf):
                print_segment_cluster_view(model.memory, topk=2)
            _cluster_out = _buf.getvalue()
            log_print(_cluster_out.rstrip())

            full_turn_text = turn.prompt + turn.response
            turn_vec = encode_turn_vector(model, tokenizer, full_turn_text)
            model.memory.observe_turn(
                turn_vec,
                raw_text=full_turn_text,
                is_reference=turn.is_reference,
            )
            model.memory.commit()

        log_print('')

    log_print('\n' + '=' * 110)
    log_print('요약')
    log_print('=' * 110)
    log_print(f'NoCtx exact : {no_ctx_hits}/{total_refs}')
    log_print(f'FullTx exact: {full_hist_hits}/{total_refs}')
    log_print(f'Inject exact: {inject_hits}/{total_refs}')

    eval_log.close()
    print(f'  평가 상세 로그 저장: {os.path.join(SAVE_DIR, "eval_detail_log.txt")}')

    with open(LOG_PATH, 'a', encoding='utf-8') as _lf:
        _lf.write(chr(10) + '=== eval ===' + chr(10))
        _lf.write('NoCtx exact : ' + str(no_ctx_hits) + '/' + str(total_refs) + chr(10))
        _lf.write('FullTx exact: ' + str(full_hist_hits) + '/' + str(total_refs) + chr(10))
        _lf.write('Inject exact: ' + str(inject_hits) + '/' + str(total_refs) + chr(10))


def main() -> None:
    set_seed(SEED)

    print('=' * 90)
    print('Trajectory-Routed Raw-Evidence Memory LLM - eval')
    print('=' * 90)

    all_convs = generate_conversations(n=200, seed=SEED)
    print(generator_diagnostics(all_convs))
    test_convs = all_convs[180:]
    print(f'평가 대화: {len(test_convs)}')

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=DTYPE,
    ).to(DEVICE)
    base_model.eval()

    model = FlowToEvidenceGPTNeoXLM(copy.deepcopy(base_model)).to(DEVICE)

    ckpt_path = os.path.join(SAVE_DIR, 'trajectory_routed_raw_evidence_poc.pt')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'체크포인트 없음: {ckpt_path}')

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    print(f'체크포인트 로드: {ckpt_path}')

    print('\n평가 시작...')
    evaluate(model=model, base_model=base_model, tokenizer=tokenizer, test_convs=test_convs)


if __name__ == '__main__':
    main()
