"""demo.py

Single-conversation demo: compares NoCtx / FullTx / Inject on one test conversation.
"""

import copy
import functools
import os
import random
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    DEVICE,
    DTYPE,
    MAX_GEN_TOKENS,
    MODEL_PATH,
    SAVE_DIR,
    SEED,
)
from data_generator import Turn, generate_conversations
from model import FlowToEvidenceGPTNeoXLM
from utils import (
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


def run_single_demo(model: FlowToEvidenceGPTNeoXLM, base_model, tokenizer, conv: List[Turn], conv_idx: int = 0) -> None:
    print('\n' + '=' * 110)
    print(f'[대화 {conv_idx}]')
    print('=' * 110)

    model.memory.clear()
    history_text = ''

    for turn in conv:
        if not turn.is_reference:
            print(f'[{turn.topic:8s}] {turn.prompt.splitlines()[0]} -> {turn.response.strip()}')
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

        no_ok, _, no_val = exact_value_hit(turn.response.strip(), pred_no_ctx)
        full_ok, _, full_val = exact_value_hit(turn.response.strip(), pred_full_hist)
        inject_ok, _, inject_val = exact_value_hit(turn.response.strip(), pred_inject)

        full_hist_tok = count_tokens(tokenizer, history_text + turn.prompt)
        inject_tok = count_tokens(tokenizer, evidence_text + '\n' + turn.prompt)

        print(f'Q: {turn.prompt.splitlines()[0]}')
        print(f'정답: {turn.response.strip()}')
        print(f'정답값: {no_val if False else turn.response.strip()}')
        print(f'NoCtx : {pred_no_ctx}  [exact={"O" if no_ok else "X"} value={no_val}]')
        print(f'FullTx: {pred_full_hist}  [exact={"O" if full_ok else "X"} value={full_val}]')
        print(f'Inject: {pred_inject}  [exact={"O" if inject_ok else "X"} value={inject_val}]')
        print(f'EvidenceText: {evidence_text}')
        print(f'TokenDiag: full_hist_tok={full_hist_tok}  inject_tok={inject_tok}')
        break



def main() -> None:
    set_seed(SEED)

    print('=' * 90)
    print('Trajectory-Routed Raw-Evidence Memory LLM - demo')
    print('=' * 90)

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

    all_convs = generate_conversations(n=200, seed=SEED)
    test_convs = all_convs[180:]
    run_single_demo(model, base_model, tokenizer, test_convs[0], conv_idx=0)


if __name__ == '__main__':
    main()
