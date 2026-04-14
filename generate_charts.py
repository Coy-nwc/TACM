"""generate_charts.py

Generate training visualization charts for README from log data.
Run once to produce PNGs in assets/.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ============================================================
# Parsed log data
# ============================================================

epochs = list(range(1, 41))

loss = [
    3.072395, 3.026862, 2.994365, 2.975255, 2.965244, 2.957375, 2.949493, 2.942050,
    2.935440, 2.929146, 2.922646, 2.918430, 2.911307, 2.905368, 2.900559, 2.898076,
    2.894609, 2.890489, 2.883862, 2.881582, 2.879243, 2.875046, 2.874200, 2.871544,
    2.870480, 2.870349, 2.865538, 2.864979, 2.865279, 2.860733, 2.860806, 2.860793,
    2.859008, 2.860030, 2.858939, 2.857172, 2.858145, 2.860293, 2.855909, 2.858156,
]

# probe data (every epoch has probe, but inject_exact/fulltx_exact only on even epochs)
evidence_hit = [
    0.6250, 0.6875, 0.9062, 0.9062, 0.8750, 0.9375, 0.9375, 0.9375,
    0.9062, 1.0000, 0.9375, 0.9375, 1.0000, 1.0000, 1.0000, 1.0000,
    1.0000, 1.0000, 0.9375, 0.9688, 0.9688, 0.9375, 0.9688, 1.0000,
    0.9688, 0.9375, 1.0000, 0.9375, 1.0000, 0.9688, 0.9375, 0.8750,
    0.9375, 0.9375, 0.9688, 0.9062, 1.0000, 0.9062, 0.9688, 0.9688,
]

top1_positive = [
    0.2812, 0.2812, 0.3125, 0.4375, 0.5938, 0.6562, 0.8125, 0.7188,
    0.7188, 0.8125, 0.7500, 0.6875, 0.8438, 0.7500, 0.7188, 0.7500,
    0.7500, 0.8438, 0.7188, 0.7812, 0.7188, 0.7812, 0.8125, 0.8438,
    0.7812, 0.7812, 0.8125, 0.7500, 0.7500, 0.7500, 0.7500, 0.6562,
    0.8438, 0.8438, 0.8438, 0.7812, 0.7812, 0.7188, 0.8750, 0.8125,
]

inject_ratio = [
    0.363, 0.303, 0.311, 0.327, 0.311, 0.291, 0.295, 0.288,
    0.292, 0.280, 0.293, 0.287, 0.286, 0.290, 0.307, 0.300,
    0.308, 0.315, 0.285, 0.307, 0.301, 0.302, 0.319, 0.321,
    0.315, 0.301, 0.308, 0.292, 0.297, 0.287, 0.306, 0.308,
    0.328, 0.307, 0.319, 0.288, 0.298, 0.313, 0.312, 0.295,
]

# inject_exact and fulltx_exact only on even epochs (2, 4, 6, ...)
gen_epochs = list(range(2, 41, 2))
inject_exact = [
    0.6250, 0.8125, 0.9062, 0.8438, 0.8438, 0.7500, 0.9062, 0.7812,
    0.8750, 0.7500, 0.8438, 0.8750, 0.7812, 0.8438, 0.8125, 0.7500,
    0.8125, 0.7812, 0.8438, 0.7812,
]
fulltx_exact = [0.5312] * 20

positive_mass = [
    0.2384, 0.1981, 0.2632, 0.3363, 0.4429, 0.4975, 0.5846, 0.5948,
    0.5684, 0.6702, 0.6289, 0.6100, 0.7156, 0.6720, 0.6807, 0.6580,
    0.6849, 0.7391, 0.6777, 0.6692, 0.6549, 0.6617, 0.7103, 0.7277,
    0.6696, 0.7054, 0.6947, 0.6953, 0.7026, 0.6681, 0.6969, 0.6502,
    0.7359, 0.6928, 0.7273, 0.7025, 0.7477, 0.6224, 0.7097, 0.7034,
]

# ============================================================
# Style
# ============================================================

plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#0d1117',
    'axes.edgecolor': '#30363d',
    'axes.labelcolor': '#c9d1d9',
    'text.color': '#c9d1d9',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'grid.color': '#21262d',
    'grid.alpha': 0.8,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})

BLUE = '#58a6ff'
GREEN = '#3fb950'
RED = '#f85149'
ORANGE = '#d29922'
PURPLE = '#bc8cff'
GRAY = '#8b949e'

# ============================================================
# Chart 1: Inject vs FullTx exact match
# ============================================================

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(gen_epochs, inject_exact, color=GREEN, marker='o', markersize=4, linewidth=2, label='Inject (memory-conditioned)')
ax.plot(gen_epochs, fulltx_exact, color=RED, linestyle='--', linewidth=2, label='FullTx (full history baseline)')
ax.fill_between(gen_epochs, fulltx_exact, inject_exact, alpha=0.15, color=GREEN)
ax.set_xlabel('Epoch')
ax.set_ylabel('Exact Match Rate')
ax.set_title('Inject vs Full-Context Exact Match')
ax.set_ylim(0.4, 1.0)
ax.set_xlim(1, 40)
ax.legend(loc='lower right', framealpha=0.3, edgecolor='#30363d')
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('assets/inject_vs_fulltx.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Chart 2: Token efficiency (inject ratio)
# ============================================================

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(epochs, inject_ratio, color=ORANGE, linewidth=2, label='inject_tok / full_hist_tok')
ax.axhline(y=1.0, color=RED, linestyle='--', linewidth=1, alpha=0.5, label='Full history (ratio=1.0)')
ax.axhline(y=np.mean(inject_ratio), color=ORANGE, linestyle=':', linewidth=1, alpha=0.7, label=f'Mean ratio = {np.mean(inject_ratio):.3f}')
ax.fill_between(epochs, inject_ratio, alpha=0.15, color=ORANGE)
ax.set_xlabel('Epoch')
ax.set_ylabel('Token Ratio (inject / full)')
ax.set_title('Token Efficiency: Injected Input vs Full History')
ax.set_ylim(0.0, 1.1)
ax.set_xlim(1, 40)
ax.legend(loc='upper right', framealpha=0.3, edgecolor='#30363d')
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('assets/token_efficiency.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Chart 3: Training loss + retrieval quality (dual axis)
# ============================================================

fig, ax1 = plt.subplots(figsize=(9, 4.5))
ax2 = ax1.twinx()

l1, = ax1.plot(epochs, loss, color=BLUE, linewidth=2, label='Loss')
l2, = ax2.plot(epochs, top1_positive, color=PURPLE, linewidth=2, alpha=0.85, label='Top-1 Positive Rate')
l3, = ax2.plot(epochs, evidence_hit, color=GREEN, linewidth=1.5, alpha=0.6, linestyle='--', label='Evidence Hit Rate')

ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss', color=BLUE)
ax2.set_ylabel('Retrieval Quality', color=PURPLE)
ax1.set_title('Training Loss & Retrieval Quality')
ax1.set_xlim(1, 40)
ax1.tick_params(axis='y', labelcolor=BLUE)
ax2.tick_params(axis='y', labelcolor=PURPLE)
ax2.set_ylim(0.0, 1.1)

lines = [l1, l2, l3]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='center right', framealpha=0.3, edgecolor='#30363d')
ax1.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('assets/loss_and_retrieval.png', dpi=150, bbox_inches='tight')
plt.close()

print('Charts saved to assets/')
