# Trajectory-Addressed Conversational Memory (PoC)

An experimental PoC for memory-augmented conversational recall, built by **New World Computing (NWC)**.

This project explores a simple idea: instead of rereading the entire conversation every time, represent the flow of dialogue as trajectory-addressed memory states, retrieve the most relevant past state for the current query, and reinsert only a small amount of raw evidence needed for answer generation.

The early results suggest that this direction is worth exploring further.

## Motivation

Long conversations are often handled by one of the following approaches:
- rereading the full context every time
- aggressively summarizing older context
- retrieving raw chunks from an external store

This project experiments with a different hybrid approach:
- encode conversation flow into segment-level memory states
- retrieve the nearest past state for the current query
- recover only a small amount of raw evidence from that state
- use both prompt-level reinjection and layer-level conditioning during generation

In short, the goal is: **less full-context rereading, more selective memory-conditioned recall**

## Current idea

The current prototype combines:
- **trajectory-addressed context memory**
- **selective raw evidence reinjection**
- **layer-level vector conditioning**
- **reference-turn-only retrieval during training**

This is **not** a pure latent-memory system. The current implementation is a hybrid design: raw evidence is still reinserted into the prompt, while memory vectors also modulate hidden states through lightweight adapters.

## High-level architecture

1. Encode each turn with a frozen base LLM
2. Build trajectory-like segment states from recent turn flow
3. Maintain an external conversational memory bank
4. Retrieve top-k relevant past states for a reference query
5. Recover a small amount of raw evidence from retrieved segments
6. Generate the answer with:
   - prompt-level evidence reinjection
   - layer-level conditioning via adapters

## What the current PoC shows

In the current synthetic conversational recall setup, the model performs better when using selective memory injection than when rereading the full conversation history.

A representative summary result:
- NoCtx exact: **2/29**
- FullTx exact: **15/29**
- Inject exact: **22/29**

In later probes, the injected input remained much smaller than the full history while still outperforming the full-context baseline.

Example from a later probe:
- `full_hist_tok = 1756.0`
- `inject_tok = 450.8`
- `inject_ratio = 0.295`
- `inject_exact_probe = 0.7812`
- `fulltx_exact_probe = 0.5312`

These numbers do not prove a general solution, but they suggest that selective memory-conditioned recall can be meaningfully better than brute-force full-context rereading in this setup.

## Training curves

The following charts are from a single training run on a controlled synthetic setup. They illustrate the behavior of this PoC, not a general claim. The base model is small (`polyglot-ko-1.3b`), the data is synthetic, and the evaluation is limited in scope.

### Inject vs Full-Context Exact Match

In this setup, the memory-conditioned injection tends to score higher than the full-context baseline. The gap is noticeable but not always stable.

![Inject vs FullTx](assets/inject_vs_fulltx.png)

### Token Efficiency

The injected input uses roughly 30% of the full history tokens. In this synthetic setting, the smaller input still performed comparably or better.

![Token Efficiency](assets/token_efficiency.png)

### Training Loss & Retrieval Quality

Loss decreases over training while retrieval quality metrics (top-1 positive rate, evidence hit rate) generally improve, though with some fluctuation.

![Loss and Retrieval](assets/loss_and_retrieval.png)

## Current implementation notes

The current code uses:
- a frozen base LLM (`polyglot-ko-1.3b`)
- an online segmenter that decides whether the current trajectory should attach to the open state or start a new state
- similarity-based retrieval over normalized memory states
- top-k evidence reconstruction from retrieved raw turns
- dual conditioning:
  - `flow_vec` for retrieved state bias
  - `detail_vec` for evidence-level detail bias

During training, retrieval/evidence injection is only applied to reference turns.

## Limitations

Current limitations include:
- segmentation quality is not yet fully stable
- ranking between nearby candidate segments needs improvement
- latest-state vs earlier-state disambiguation can still fail
- the base model is relatively weak for this level of conversational complexity
- experiments so far are limited to a controlled synthetic setup

This is an early-stage PoC, not a finished system.

## What this project does *not* claim

This project does **not** claim:
- a complete solution to long-context memory
- a production-ready conversational memory system
- a pure latent recall mechanism without raw evidence
- broad generalization beyond the current synthetic setting

A more accurate description is:

> a promising PoC showing that trajectory-addressed conversational memory with selective raw evidence reinjection can outperform full-context rereading under a smaller input budget

## Why it may be useful

This prototype suggests that there is value in treating long conversational memory as an **addressed state space** rather than always forcing the model to reread the entire raw history.

If the memory states, retrieval ranking, and evidence selection can be improved further, this direction may offer a practical alternative to brute-force long-context prompting.

## Next steps

- improve segment quality
- improve state ranking and latest-value retrieval
- test with a stronger base model
- evaluate beyond synthetic conversations
- reduce dependence on prompt-level raw evidence over time
- build a small interactive demo

## Tested environment

- Python 3.12.13
- PyTorch 2.10.0 (CUDA 12.8)
- Transformers 5.0.0
- Google Colab (NVIDIA GPU runtime)

## Status

Experimental research prototype. Shared to document the idea, the implementation direction, and the current empirical signal.

## Author

**KIM MIN SUNG (Coy)** — Project Lead & CEO at New World Computing (NWC)

New World Computing (NWC) is a small two-person team based in South Korea, still in the early stages of building. We're exploring memory-augmented AI systems with limited resources, and this PoC is one of our first public steps.

If you're interested in this direction or can offer compute resources for further experiments, feel free to reach out.

## Contact

For questions or inquiries, please reach out to **support@new-world-computing.com**.
