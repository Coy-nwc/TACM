"""config.py

All constants and hyperparameters for the TACM PoC.
"""

import os
import torch

# ============================================================
# Paths
# ============================================================

SAVE_DIR = os.environ.get('TACM_SAVE_DIR', './checkpoints')
MODEL_PATH = os.environ.get('TACM_MODEL_PATH', './polyglot-ko-1.3b')
os.makedirs(SAVE_DIR, exist_ok=True)
LOG_PATH = os.path.join(SAVE_DIR, 'training_log.txt')

# ============================================================
# General
# ============================================================

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float32
SEED = 42
RESET = True
TRAIN_EPOCHS = 40
LR = 1e-4
MAX_GEN_TOKENS = 32

# ============================================================
# Train probe
# ============================================================

TRAIN_PROBE_MAX_REFS = 32
TRAIN_PROBE_EVERY = 1
TRAIN_PROBE_GEN_EVERY = 2
TRAIN_PROBE_MAX_NEW_TOKENS = 24

# ============================================================
# Segmenter
# ============================================================

SEG_COMMIT_THRESHOLD = 0.30
SEG_MIN_SEGMENT_LEN = 2

SEG_VAR_REG = 0.01

SEG_CTX_WINDOW = 24
SEG_CTX_LAYERS = 2
SEG_CTX_HEADS = 8
SEG_CTX_DROPOUT = 0.10

SEG_WARMUP_EPOCHS = 1

SEG_LR_SCALE = 0.05

SEG_COMPAT_AUX_WEIGHT = 0.20
SEG_RETR_SCORE_SCALE = 8.0

# ============================================================
# Evidence
# ============================================================

POC_NO_EVIDENCE_CLIP = True

TOPK_SEGMENTS = 5
EVIDENCE_MAX_TURNS = 6
EVIDENCE_MAX_CHARS = 640
REF_LOSS_WEIGHT = 1.5
RETRIEVAL_AUX_WEIGHT = 0.30
EXCLUDE_REFERENCE_TURNS = True

# ============================================================
# Data generator
# ============================================================

GEN_INIT_TOPICS_MIN = 2
GEN_INIT_TOPICS_MAX = 5

GEN_BODY_STEPS_SHORT = (10, 16)
GEN_BODY_STEPS_MEDIUM = (18, 28)
GEN_BODY_STEPS_LONG = (28, 40)

GEN_LONG_CONV_PROB = 0.12
GEN_MEDIUM_CONV_PROB = 0.25

GEN_NOISE_BURST_SHORT = (0, 2)
GEN_NOISE_BURST_LONG = (1, 3)

GEN_DISTRACTOR_BLOCK_PROB = 0.06
GEN_DISTRACTOR_BLOCK_LEN = (2, 5)

GEN_TAIL_REF_MIN = 4
GEN_TAIL_REF_MAX = 6

GEN_FORCED_EARLY_FACT_PROB = 0.75
GEN_FORCE_EARLY_ZONE = 0.20
