
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'mathtext.fontset': 'stix',
    'axes.edgecolor': '#334155',
    'axes.linewidth': 0.9,
    'xtick.color': '#334155',
    'ytick.color': '#334155',
    'text.color': '#0F172A',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'legend.frameon': True,
    'legend.edgecolor': '#CBD5E1',
    'legend.facecolor': 'white',
    'legend.framealpha': 0.96,
})

ROOT = Path('results/runs')
OUT = Path('figures')
OUT.mkdir(parents=True, exist_ok=True)

C_OURS   = '#C85A32'
C_BLUE   = '#2B6CB0'
C_GREEN  = '#2E7D32'
C_SLATE  = '#475569'
C_PURPLE = '#6B46C1'
C_AMBER  = '#B7791F'
C_GRAY   = '#94A3B8'
C_RED    = '#B91C1C'

def jload(p): return json.loads(Path(p).read_text())

def style_ax(ax, grid_axis='y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle='--', alpha=0.32, color='#94A3B8', zorder=0)
    ax.set_axisbelow(True)

def get_util_mean(run_rel):
    u = jload(ROOT / run_rel / 'noveltybench_utility.json')['judges']
    return 0.5 * (u['glm54']['nb_util_p08_at_4'] + u['kimi31']['nb_util_p08_at_4'])

def get_m500(run_rel):
    p = ROOT / run_rel / 'math500_full_summary.json'
    return jload(p) if p.exists() else jload(ROOT / run_rel / 'eval_summary.json')['math']

def get_extra(run, bench):
    return jload(ROOT / run / f'extra_math_{bench}.json')

# ==============================================================================
# FIGURE 1: Pareto Frontier (4B, external baselines only!) + Hard-Problem Knowledge Collapse (Phi-4-mini)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.55), gridspec_kw={'width_ratios': [1.08, 1.0]})
fig.patch.set_facecolor('white')

style_ax(ax1, 'both')
# External baselines + Base + Ours ONLY (Fork-Only ablation reserved for Table 4 & Fig 4!)
pts_4b = [
    ('r1_base_qwen35_4b',     'Base',               C_GRAY,   'o', 72,  (9, -3)),
    ('r1_standard_qwen35_4b', 'Standard GRPO',      C_SLATE,  's', 78,  (-52, -16)),
    ('r4_cliphigh_qwen35_4b', 'Clip-Higher',        C_PURPLE, 'D', 76,  (-66, 9)),
    ('r2_ent002_qwen35_4b',   'Global Ent (0.002)', '#64748B','v', 68,  (-108, -3)),
    ('r2_ent005_qwen35_4b',   'Global Ent (0.005)', C_AMBER,  '^', 78,  (9, -5)),
    ('r1_dra_qwen35_4b',      'DRA-GRPO',           C_GREEN,  'P', 90,  (9, 4)),
    ('r1_ours_qwen35_4b',     'Ours (CGFD-GRPO)',   C_OURS,   '*', 310, (-126, 9)),
]

ht_runs = ['r1_standard_qwen35_4b', 'r4_temp10_std_qwen35_4b', 'r4_temp12_std_qwen35_4b', 'r4_temp14_std_qwen35_4b']
ht_x = [get_util_mean(r) for r in ht_runs]
ht_y = [get_m500(r)['pass@8'] * 100 for r in ht_runs]
ax1.plot(ht_x, ht_y, color='#64748B', ls='--', lw=1.45, zorder=2, label=r'High-Temp Decoding ($T\uparrow \rightarrow 1.4$)')
ht_labels = [('', (0,0)), ('T=1.0', (7, 4)), ('T=1.2', (5, -13)), ('T=1.4', (-28, 9))]
for i in range(1, 4):
    ax1.scatter(ht_x[i], ht_y[i], facecolor='white', edgecolor='#475569', marker='o', s=60, lw=1.5, zorder=4)
    ax1.annotate(ht_labels[i][0], (ht_x[i], ht_y[i]), xytext=ht_labels[i][1], textcoords='offset points',
                 fontsize=8.3, color='#475569', fontweight='semibold')

for run, lbl, col, mk, sz, off in pts_4b:
    ux = get_util_mean(run)
    py = get_m500(run)['pass@8'] * 100
    is_ours = (run == 'r1_ours_qwen35_4b')
    ec = '#7C2D12' if is_ours else 'white'
    lw = 1.25 if is_ours else 0.7
    ax1.scatter(ux, py, s=sz, marker=mk, facecolor=col, edgecolor=ec, linewidth=lw, zorder=(6 if is_ours else 5))
    ax1.annotate(lbl, (ux, py), xytext=off, textcoords='offset points',
                 fontsize=(9.8 if is_ours else 8.3), fontweight=('bold' if is_ours else 'normal'),
                 color=(C_OURS if is_ours else '#1E293B'), zorder=7)

# Undisputed Pareto frontier reference lines anchored cleanly at Ours
ours_x, ours_y = get_util_mean('r1_ours_qwen35_4b'), get_m500('r1_ours_qwen35_4b')['pass@8'] * 100
ax1.axhline(ours_y, xmin=0, xmax=(ours_x - 3.45)/(4.10 - 3.45), color=C_OURS, ls=':', lw=1.0, alpha=0.6)
ax1.axvline(ours_x, ymin=0, ymax=(ours_y - 51.5)/(83.5 - 51.5), color=C_OURS, ls=':', lw=1.0, alpha=0.6)

# Collapsed Global Ent (alpha=0.02) callout pill
ent02_x = get_util_mean('r1_entropy_qwen35_4b')
ax1.annotate(
    f'Global Ent ($\\alpha$=0.02)\nCollapsed: p@8=0.0%, Util={ent02_x:.2f} ↓',
    xy=(ent02_x, 51.7), xytext=(3.47, 58.2),
    fontsize=7.7, color=C_RED, fontweight='semibold',
    bbox=dict(boxstyle='round,pad=0.28', fc='#FEF2F2', ec='#FCA5A5', lw=0.9),
    arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.2)
)

ax1.set_xlim(3.45, 4.10)
ax1.set_ylim(51.5, 83.5)
ax1.set_xlabel(r'NoveltyBench Deduplicated Utility $\mathrm{Util}_{0.8}@4$ (GLM-5.4 & Kimi-3.1 Mean) $\uparrow$', fontsize=9.3, fontweight='semibold')
ax1.set_ylabel('Full MATH-500 pass@8 (%) $\\uparrow$', fontsize=9.5, fontweight='semibold')
ax1.set_title('(a) Accuracy–Utility Pareto Frontier (Qwen3.5-4B)', fontsize=10.8, fontweight='bold', pad=8)
ax1.legend(loc='lower right', fontsize=8.0)

# --- (b) Hard-Problem Knowledge Collapse on Phi-4-mini ---
style_ax(ax2, 'y')
benches_p4 = [
    ('amc23',    'pass@16', 'AMC23\n(p@16)'),
    ('olympiad', 'pass@8',  'Olympiad\n(p@8)'),
    ('minerva',  'pass@8',  'Minerva\n(p@8)'),
    ('aime24',   'pass@16', 'AIME24\n(p@16)'),
    ('aime25',   'pass@16', 'AIME25\n(p@16)'),
]
arms_p4 = [
    ('r2_standard_phi4_mini', 'Standard GRPO', C_SLATE),
    ('r2_dra_phi4_mini',      'DRA-GRPO',      C_GREEN),
    ('r2_ent005_phi4_mini',   'Global Ent (0.005)', C_AMBER),
    ('r2_ours_phi4_mini',     'Ours (CGFD-GRPO)',   C_OURS),
]
x = np.arange(len(benches_p4))
w = 0.195

ax2.axhspan(-14.2, 0, facecolor='#FEF2F2', alpha=0.65, zorder=0)
ax2.axhline(0, color='#1E293B', lw=1.2, ls='--', zorder=2)
ax2.text(4.42, -13.6, 'Knowledge Collapse (< Base)', ha='right', va='bottom', fontsize=8.1, color=C_RED, style='italic', fontweight='semibold')

for idx, (arm, lbl, col) in enumerate(arms_p4):
    deltas = [(get_extra(arm, b)[met] - get_extra('r2_base_phi4_mini', b)[met]) * 100 for b, met, _ in benches_p4]
    offset = (idx - 1.5) * w
    ax2.bar(x + offset, deltas, width=w*0.92, label=lbl, color=col,
            edgecolor=('#7C2D12' if 'ours' in arm else 'white'), linewidth=(0.9 if 'ours' in arm else 0.5), zorder=3)
    if 'ours' in arm:
        for bi, val in enumerate(deltas):
            if bi >= 2:
                ax2.text(x[bi] + offset, val + 0.45, f'+{val:.1f}', ha='center', va='bottom',
                         fontsize=8.0, fontweight='bold', color=C_OURS)

# Crisp thin red bracket spanning ALL 3 collapsed baselines on AIME25 (Std / DRA / Global Ent = -10.0)
bx_l = x[4] - 1.5 * w - w * 0.42
bx_r = x[4] + 0.5 * w + w * 0.42
bx_m = 0.5 * (bx_l + bx_r)
by_top = -10.25
by_bot = -10.65
ax2.plot([bx_l, bx_l, bx_r, bx_r], [by_top, by_bot, by_bot, by_top], color=C_RED, lw=1.0, zorder=5)
ax2.text(bx_m, by_bot - 0.22, 'All −10.0', ha='center', va='top', fontsize=7.8, fontweight='bold', color=C_RED, zorder=6)

ax2.set_xticks(x)
ax2.set_xticklabels([b[2] for b in benches_p4], fontsize=8.8)
ax2.set_ylim(-14.2, 15.2)
ax2.set_ylabel(r'$\Delta$ pass@k vs. Base (percentage points)', fontsize=9.5, fontweight='semibold')
ax2.set_title('(b) Hard-Problem Knowledge Collapse (Phi-4-mini)', fontsize=10.8, fontweight='bold', pad=8)
ax2.legend(loc='upper right', fontsize=7.9, ncol=2, columnspacing=0.8)

plt.tight_layout(w_pad=2.0)
fig.savefig(OUT / 'fig1_pareto_and_collapse.png', dpi=300, bbox_inches='tight')
fig.savefig(OUT / 'fig1_pareto_and_collapse.pdf', bbox_inches='tight')
plt.close(fig)

# ==============================================================================
# FIGURE 2: Difficulty-Monotonic Gain Law (L1->L5) + 6-Benchmark MDiv
# ==============================================================================
fig = plt.figure(figsize=(12.6, 4.65))
fig.patch.set_facecolor('white')
gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1, 1], hspace=0.40, wspace=0.25)

ax1 = fig.add_subplot(gs[:, 0])
style_ax(ax1, 'y')

levels = ['1', '2', '3', '4', '5']
lvl_labels = ['Level 1\n(n=43)', 'Level 2\n(n=90)', 'Level 3\n(n=105)', 'Level 4\n(n=128)', 'Level 5\n(n=134)']
lx = np.arange(5)

def lvl_delta(arm, std_arm):
    da = get_m500(arm)['by_level']; ds = get_m500(std_arm)['by_level']
    return [(da[l]['pass@8'] - ds[l]['pass@8']) * 100 for l in levels]

d_4b_ours = lvl_delta('r1_ours_qwen35_4b', 'r1_standard_qwen35_4b')
d_9b_ours = lvl_delta('r3_ours_qwen35_9b', 'r3_standard_qwen35_9b')
d_4b_clip = lvl_delta('r4_cliphigh_qwen35_4b', 'r1_standard_qwen35_4b')
d_4b_ent  = lvl_delta('r2_ent005_qwen35_4b', 'r1_standard_qwen35_4b')

ax1.axhline(0, color='#64748B', lw=1.0, ls='--', zorder=1)
ax1.plot(lx, d_4b_ours, color=C_OURS,   lw=2.5, marker='o', ms=7.2, label='Qwen3.5-4B: Ours vs. Standard', zorder=5)
ax1.plot(lx, d_9b_ours, color=C_BLUE,   lw=2.3, marker='s', ms=6.5, label='Qwen3.5-9B: Ours vs. Standard', zorder=4)
ax1.plot(lx, d_4b_clip, color=C_PURPLE, lw=1.7, ls='--', marker='D', ms=5.2, label='Qwen3.5-4B: Clip-Higher vs. Standard', zorder=3)
ax1.plot(lx, d_4b_ent,  color=C_AMBER,  lw=1.7, ls=':',  marker='^', ms=5.5, label='Qwen3.5-4B: Global Ent (0.005) vs. Standard', zorder=3)

# Clean non-overlapping annotations
for i, v in enumerate(d_4b_ours):
    if i == 0:
        ax1.annotate(f'+{v:.1f}', (lx[i], v), xytext=(0, -14), textcoords='offset points', ha='center', fontsize=8.1, fontweight='bold', color=C_OURS)
    elif i == 1:
        ax1.annotate(f'+{v:.1f}', (lx[i], v), xytext=(-22, 3), textcoords='offset points', ha='center', fontsize=8.2, fontweight='bold', color=C_OURS)
    else:
        ax1.annotate(f'+{v:.1f}', (lx[i], v), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8.3, fontweight='bold', color=C_OURS)

for i, v in enumerate(d_9b_ours):
    if i == 1:
        ax1.annotate(f'+{v:.1f}', (lx[i], v), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8.1, fontweight='bold', color=C_BLUE)
    elif i == 4:
        ax1.annotate(f'+{v:.1f}', (lx[i], v), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8.1, fontweight='bold', color=C_BLUE)

ax1.annotate(f'+{d_4b_clip[4]:.1f}', (4.0, d_4b_clip[4]), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=7.8, color=C_PURPLE)

ax1.set_xticks(lx)
ax1.set_xticklabels(lvl_labels, fontsize=8.8)
ax1.set_ylim(-2.4, 21.5)
ax1.set_xlim(-0.30, 4.35)
ax1.set_ylabel(r'MATH-500 $\Delta$ pass@8 over Standard GRPO (pts)', fontsize=9.4, fontweight='semibold')
ax1.set_title('(a) Difficulty-Monotonic Gain Law (Full MATH-500)', fontsize=10.6, fontweight='bold', pad=8)
ax1.legend(loc='upper left', fontsize=7.8)

# --- (b) 6-Benchmark MDiv (ample vertical headroom so legend NEVER clips numbers!) ---
b6 = ['MATH-500', 'AMC23', 'AIME24', 'AIME25', 'Minerva', 'Olympiad']
bx = np.arange(len(b6))

def get_mdiv_list(run):
    return [
        get_m500(run)['correct_skel_cos_dist'],
        get_extra(run, 'amc23')['MDiv'],
        get_extra(run, 'aime24')['MDiv'],
        get_extra(run, 'aime25')['MDiv'],
        get_extra(run, 'minerva')['MDiv'],
        get_extra(run, 'olympiad')['MDiv'],
    ]

ax2t = fig.add_subplot(gs[0, 1])
style_ax(ax2t, 'y')
w4 = 0.20
for idx, (run, lbl, col) in enumerate([
    ('r1_standard_qwen35_4b', 'Standard',    C_SLATE),
    ('r4_cliphigh_qwen35_4b', 'Clip-Higher', C_PURPLE),
    ('r2_ent005_qwen35_4b',   'Ent (0.005)', C_AMBER),
    ('r1_ours_qwen35_4b',     'Ours (CGFD)', C_OURS),
]):
    vals = get_mdiv_list(run)
    off = (idx - 1.5) * w4
    ax2t.bar(bx + off, vals, width=w4*0.9, label=lbl, color=col, edgecolor='white', lw=0.4, zorder=3)
    if 'ours' in run:
        for bi, v in enumerate(vals):
            ax2t.text(bx[bi] + off, v + 0.0025, f'{v:.3f}'[1:], ha='center', va='bottom', fontsize=6.9, fontweight='bold', color=C_OURS)
ax2t.set_xticks(bx)
ax2t.set_xticklabels([])
ax2t.set_ylim(0, 0.114)
ax2t.set_yticks([0.00, 0.04, 0.08])
ax2t.set_ylabel('MDiv (4B)', fontsize=8.8, fontweight='semibold')
ax2t.set_title('(b) Correct-Solution Strategy Diversity (MDiv) Across 6 Math Benchmarks', fontsize=10.2, fontweight='bold', pad=8)
ax2t.legend(loc='upper right', ncol=4, fontsize=7.1, columnspacing=0.55, handletextpad=0.35)

ax2b = fig.add_subplot(gs[1, 1])
style_ax(ax2b, 'y')
w3 = 0.24
for idx, (run, lbl, col) in enumerate([
    ('r3_standard_qwen35_9b', 'Standard',    C_SLATE),
    ('r3_ent005_qwen35_9b',   'Ent (0.005)', C_AMBER),
    ('r3_ours_qwen35_9b',     'Ours (CGFD)', C_BLUE),
]):
    vals = get_mdiv_list(run)
    off = (idx - 1.0) * w3
    ax2b.bar(bx + off, vals, width=w3*0.9, label=lbl, color=col, edgecolor='white', lw=0.4, zorder=3)
    if 'ours' in run:
        for bi, v in enumerate(vals):
            ax2b.text(bx[bi] + off, v + 0.0025, f'{v:.3f}'[1:], ha='center', va='bottom', fontsize=6.9, fontweight='bold', color=C_BLUE)
ax2b.set_xticks(bx)
ax2b.set_xticklabels(b6, fontsize=8.5)
ax2b.set_ylim(0, 0.132)
ax2b.set_yticks([0.00, 0.05, 0.10])
ax2b.set_ylabel('MDiv (9B)', fontsize=8.8, fontweight='semibold')
ax2b.legend(loc='upper right', ncol=3, fontsize=7.3, columnspacing=0.7, handletextpad=0.4)

fig.savefig(OUT / 'fig2_difficulty_and_mdiv.png', dpi=300, bbox_inches='tight')
fig.savefig(OUT / 'fig2_difficulty_and_mdiv.pdf', bbox_inches='tight')
plt.close(fig)

# ==============================================================================
# FIGURE 3: High-Temperature Decoding Control (Zero overlap between lines & bars!)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.55))
fig.patch.set_facecolor('white')

ht_order = [
    ('r1_standard_qwen35_4b',   'Std\n(Default)'),
    ('r4_temp10_std_qwen35_4b', 'Std\n(T=1.0)'),
    ('r4_temp12_std_qwen35_4b', 'Std\n(T=1.2)'),
    ('r4_temp14_std_qwen35_4b', 'Std\n(T=1.4)'),
    ('r1_ours_qwen35_4b',       'Ours\n(Default)'),
]
hx = np.arange(len(ht_order))

# --- (a) Full MATH-500 p@1, p@8 + MDiv ---
style_ax(ax1, 'y')
p1s = [get_m500(r)['pass@1'] * 100 for r, _ in ht_order]
p8s = [get_m500(r)['pass@8'] * 100 for r, _ in ht_order]
mds = [get_m500(r)['correct_skel_cos_dist'] for r, _ in ht_order]

bw = 0.34
ax1.bar(hx - bw/2, p1s, width=bw, color=['#94A3B8']*4 + ['#E69A7B'], edgecolor='white', label='MATH-500 pass@1 (%)', zorder=3)
ax1.bar(hx + bw/2, p8s, width=bw, color=[C_SLATE]*4 + [C_OURS], edgecolor='white', label='MATH-500 pass@8 (%)', zorder=3)

for i in range(len(ht_order)):
    ax1.text(hx[i] - bw/2, p1s[i] + 0.9, f'{p1s[i]:.1f}', ha='center', va='bottom', fontsize=7.6, color=('#9A3B18' if i==4 else '#475569'), fontweight=('bold' if i==4 else 'normal'))
    ax1.text(hx[i] + bw/2, p8s[i] + 0.9, f'{p8s[i]:.1f}', ha='center', va='bottom', fontsize=7.8, color=(C_OURS if i==4 else '#1E293B'), fontweight='bold')

ax1.axvline(3.5, color='#94A3B8', ls='--', lw=1.1, zorder=2)

ax1r = ax1.twinx()
ax1r.spines['top'].set_visible(False)
ax1r.spines['right'].set_color(C_BLUE)
ax1r.tick_params(axis='y', colors=C_BLUE)
ax1r.plot(hx, mds, color=C_BLUE, lw=2.1, marker='D', ms=6.0, label='Strategy Div. (MDiv)', zorder=5)
for i, v in enumerate(mds):
    if i == 4:
        ax1r.annotate(f'{v:.3f}', (hx[i], v), xytext=(-22, 6), textcoords='offset points', ha='center', fontsize=7.8, fontweight='bold', color=C_BLUE,
                      bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
    else:
        ax1r.annotate(f'{v:.3f}', (hx[i], v), xytext=(0, -14), textcoords='offset points', ha='center', fontsize=7.6, fontweight='bold', color=C_BLUE,
                      bbox=dict(boxstyle='round,pad=0.10', fc='white', ec='none', alpha=0.82))

ax1.set_xticks(hx)
ax1.set_xticklabels([lbl for _, lbl in ht_order], fontsize=8.8)
ax1.set_ylim(32, 89)
ax1r.set_ylim(0.015, 0.090)
ax1.set_ylabel('Full MATH-500 Accuracy (%) $\\uparrow$', fontsize=9.4, fontweight='semibold')
ax1r.set_ylabel('Correct Strategy Diversity (MDiv) $\\uparrow$', fontsize=9.2, fontweight='semibold', color=C_BLUE)
ax1.set_title('(a) In-Domain Reasoning: High-T Hurts Accuracy & Fails MDiv', fontsize=10.2, fontweight='bold', pad=8)

h1, lab1 = ax1.get_legend_handles_labels()
h2, lab2 = ax1r.get_legend_handles_labels()
ax1.legend(h1 + h2, lab1 + lab2, loc='upper left', fontsize=7.7)

# --- (b) Cross-Domain: Quality Lines (upper band) + Utility Bars (cleanly separated lower band!) ---
style_ax(ax2, 'y')
q27s  = [jload(ROOT/r/'quality_judge.json')['mean_quality'] for r, _ in ht_order]
glms  = [jload(ROOT/r/'quality_judge_glm-5.4.json')['mean_quality'] for r, _ in ht_order]
kimis = [jload(ROOT/r/'quality_judge_kimi-k3.1-pro.json')['mean_quality'] for r, _ in ht_order]
utils = [get_util_mean(r) for r, _ in ht_order]

ax2.axvline(3.5, color='#94A3B8', ls='--', lw=1.1, zorder=2)

# Utility bars sit cleanly in lower band (right axis 2.8 -> 6.8 puts 3.5..4.03 in bottom ~30%!)
ax2r = ax2.twinx()
ax2r.spines['top'].set_visible(False)
ax2r.spines['right'].set_color(C_OURS)
ax2r.tick_params(axis='y', colors=C_OURS)
ax2r.bar(hx, utils, width=0.44, color=['#F3D5C8']*4 + [C_OURS], alpha=0.65, edgecolor=C_OURS, lw=0.9, label=r'NoveltyBench $\mathrm{Util}_{0.8}@4$ ↑', zorder=1)
for i, u in enumerate(utils):
    # Place bar value cleanly INSIDE upper part of each bar so ZERO collision with quality lines above!
    ax2r.text(hx[i], u - 0.14, f'{u:.2f}', ha='center', va='top', fontsize=7.8, fontweight='bold', color=('white' if i==4 else '#9A3B18'), zorder=6)

# Quality lines sit cleanly in upper band (left axis 3.4 -> 8.65 puts 5.38..7.67 well above bars!)
ax2.plot(hx[:4], q27s[:4],  color='#64748B', lw=1.9, marker='s', ms=5.8, label='Qwen3.6-27B (raw qual.)', zorder=4)
ax2.plot(hx[:4], glms[:4],  color=C_BLUE,    lw=2.0, marker='o', ms=6.0, label='GLM-5.4 (raw qual.)', zorder=4)
ax2.plot(hx[:4], kimis[:4], color=C_GREEN,   lw=2.0, marker='^', ms=6.2, label='Kimi-K3.1 (raw qual.)', zorder=4)

ax2.scatter([4], [q27s[4]],  color='#64748B', marker='s', s=55, zorder=5)
ax2.scatter([4], [glms[4]],  color=C_BLUE,    marker='o', s=58, zorder=5)
ax2.scatter([4], [kimis[4]], color=C_GREEN,   marker='^', s=62, zorder=5)
ax2.text(4.12, q27s[4],      f'{q27s[4]:.2f}',  va='center', fontsize=7.6, color='#475569', fontweight='bold')
ax2.text(4.12, glms[4]+0.05, f'{glms[4]:.2f}',  va='center', fontsize=7.6, color=C_BLUE, fontweight='bold')
ax2.text(4.12, kimis[4]-0.08,f'{kimis[4]:.2f}', va='center', fontsize=7.6, color=C_GREEN, fontweight='bold')

ax2.annotate('26% low-qual (≤3)', xy=(3, kimis[3]), xytext=(1.55, 5.20),
             fontsize=7.8, color=C_RED, fontweight='semibold',
             bbox=dict(boxstyle='round,pad=0.24', fc='#FEF2F2', ec='#FCA5A5', lw=0.8),
             arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.1))

ax2.set_xticks(hx)
ax2.set_xticklabels([lbl for _, lbl in ht_order], fontsize=8.8)
ax2.set_xlim(-0.5, 4.62)
ax2.set_ylim(3.5, 8.85)
ax2.set_yticks([4, 5, 6, 7, 8])
ax2r.set_ylim(2.7, 7.1)
ax2r.set_yticks([3.0, 3.5, 4.0, 4.5])
ax2.set_ylabel('3-Family Raw Quality Score (1–10) $\\uparrow$', fontsize=9.4, fontweight='semibold')
ax2r.set_ylabel(r'Deduplicated Utility $\mathrm{Util}_{0.8}@4$ $\uparrow$', fontsize=9.2, fontweight='semibold', color=C_OURS)
ax2.set_title('(b) Cross-Domain Quality Collapse vs. Deduplicated Utility', fontsize=10.2, fontweight='bold', pad=8)

h1, lab1 = ax2.get_legend_handles_labels()
h2, lab2 = ax2r.get_legend_handles_labels()
ax2.legend(h1 + h2, lab1 + lab2, loc='upper right', fontsize=7.2, ncol=2, columnspacing=0.6)

plt.tight_layout(w_pad=2.2)
fig.savefig(OUT / 'fig3_hightemp_control.png', dpi=300, bbox_inches='tight')
fig.savefig(OUT / 'fig3_hightemp_control.pdf', bbox_inches='tight')
plt.close(fig)

# ==============================================================================
# FIGURE 4: Long-Horizon 400-Step Stability (Edge-padded smooth + clean legend!)
# ==============================================================================
fig = plt.figure(figsize=(12.6, 4.65))
fig.patch.set_facecolor('white')
gs = gridspec.GridSpec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1, 1], hspace=0.35, wspace=0.25)

ax1 = fig.add_subplot(gs[:, 0])
style_ax(ax1, 'both')

def load_tm(run):
    rows = [json.loads(l) for l in open(ROOT/run/'train_metrics.jsonl') if l.strip()]
    rows = [r for r in rows if r.get('entropy', 0) > 0 and 'step' in r]
    by_s = {int(r['step']): r for r in rows}
    st = sorted(by_s.keys())
    return (
        np.array(st),
        np.array([by_s[s].get('fork_entropy', 0) for s in st]),
        np.array([by_s[s].get('non_fork_entropy', 0) for s in st]),
    )

def smooth_edge(y, w=5):
    if len(y) < w: return y
    pad = w // 2
    yp = np.pad(y, (pad, pad), mode='edge')
    return np.convolve(yp, np.ones(w)/w, mode='valid')

s_ent, fk_ent, nf_ent = load_tm('r1_entropy_qwen35_4b')
s_std, fk_std, nf_std = load_tm('r1_standard_qwen35_4b')
s_nd,  fk_nd,  nf_nd  = load_tm('r4_long400_no_div_qwen35_4b')
s_ou,  fk_ou,  nf_ou  = load_tm('r4_long400_ours_qwen35_4b')

ax1.plot(s_ent, nf_ent, color=C_RED, lw=2.1, ls='--', label='Global Ent ($\\alpha$=0.02): non-fork $H$ (collapses)', zorder=5)
ax1.plot(s_nd,  fk_nd,  color=C_AMBER, lw=0.75, alpha=0.25)
ax1.plot(s_nd,  smooth_edge(fk_nd, 5), color=C_AMBER, lw=2.1, label='Fork-Only (w/o Div): fork $H$ (400 steps)', zorder=4)
ax1.plot(s_ou,  fk_ou,  color=C_OURS,  lw=0.75, alpha=0.25)
ax1.plot(s_ou,  smooth_edge(fk_ou, 5), color=C_OURS,  lw=2.3, label='Ours (Full CGFD): fork $H$ (400 steps)', zorder=4)
ax1.plot(s_ou,  smooth_edge(nf_ou, 5), color=C_BLUE,  lw=1.7, ls='-.', label='Ours (Full CGFD): non-fork $H$ (400 steps)', zorder=3)
ax1.plot(s_std, fk_std, color=C_SLATE, lw=1.6, ls=':', label='Standard GRPO: fork $H$ (150 steps)', zorder=3)

ax1.axvline(150, color='#64748B', lw=1.0, ls='--', alpha=0.7)
ax1.text(154, 11.4, '150-step\nhorizon', fontsize=7.6, color='#475569', va='top')
ax1.annotate('Collapse:\nMATH = 0.0%', xy=(148, nf_ent[-1]), xytext=(36, 9.6),
             fontsize=7.9, fontweight='bold', color=C_RED,
             bbox=dict(boxstyle='round,pad=0.25', fc='#FEF2F2', ec='#FCA5A5', lw=0.85),
             arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.2))

ax1.set_xlim(0, 410)
ax1.set_ylim(-0.3, 12.2)
ax1.set_xlabel('GRPO Training Step', fontsize=9.4, fontweight='semibold')
ax1.set_ylabel('Token-Level Entropy (nats)', fontsize=9.4, fontweight='semibold')
ax1.set_title('(a) Training Entropy Dynamics: Selective vs. Global Entropy', fontsize=10.3, fontweight='bold', pad=8)
# Put legend cleanly in the huge open corridor x=180..405, y=2.2..5.5!
ax1.legend(loc='center right', bbox_to_anchor=(0.99, 0.36), fontsize=7.1, ncol=1, framealpha=0.95)

# --- (b) Long-Horizon Full MATH-500 MDiv (top) & GLM-5.4 Quality (bottom) ---
steps_ev = [150, 200, 250, 300, 350, 400]
nd_mdiv = [get_m500('r2_ablate_no_div_qwen35_4b')['correct_skel_cos_dist']] + [
    get_m500(f'r4_long400_no_div_qwen35_4b/eval_step{s}')['correct_skel_cos_dist'] for s in steps_ev[1:]
]
ou_mdiv = [get_m500('r1_ours_qwen35_4b')['correct_skel_cos_dist']] + [
    get_m500(f'r4_long400_ours_qwen35_4b/eval_step{s}')['correct_skel_cos_dist'] for s in steps_ev[1:]
]
nd_glm = [jload(ROOT/'r2_ablate_no_div_qwen35_4b'/'quality_judge_glm-5.4.json')['mean_quality']] + [
    jload(ROOT/f'r4_long400_no_div_qwen35_4b/eval_step{s}/quality_judge_glm-5.4.json')['mean_quality'] for s in steps_ev[1:]
]
ou_glm = [jload(ROOT/'r1_ours_qwen35_4b'/'quality_judge_glm-5.4.json')['mean_quality']] + [
    jload(ROOT/f'r4_long400_ours_qwen35_4b/eval_step{s}/quality_judge_glm-5.4.json')['mean_quality'] for s in steps_ev[1:]
]

ax2t = fig.add_subplot(gs[0, 1])
style_ax(ax2t, 'y')
ax2t.plot(steps_ev, ou_mdiv, color=C_OURS,  lw=2.3, marker='o', ms=6.0, label='Ours (Full CGFD)', zorder=4)
ax2t.plot(steps_ev, nd_mdiv, color=C_AMBER, lw=2.0, ls='--', marker='s', ms=5.5, label='Fork-Only (w/o Div)', zorder=3)
ax2t.fill_between(steps_ev[2:], nd_mdiv[2:], ou_mdiv[2:], color=C_OURS, alpha=0.14, zorder=2)
ax2t.text(325, 0.059, '+21% mean MDiv\n(200–400 steps)', ha='center', va='center', fontsize=7.6, fontweight='bold', color=C_OURS)
ax2t.set_xticks(steps_ev)
ax2t.set_xticklabels([])
ax2t.set_ylim(0.036, 0.080)
ax2t.set_ylabel('Full-500 MDiv $\\uparrow$', fontsize=8.8, fontweight='semibold')
ax2t.set_title('(b) Sustained Strategy Diversity & Quality (Steps 150→400)', fontsize=10.2, fontweight='bold', pad=8)
ax2t.legend(loc='lower left', fontsize=7.4, ncol=2)

ax2b = fig.add_subplot(gs[1, 1])
style_ax(ax2b, 'y')
ax2b.plot(steps_ev, ou_glm, color=C_OURS,  lw=2.3, marker='o', ms=6.0, zorder=4)
ax2b.plot(steps_ev, nd_glm, color=C_AMBER, lw=2.0, ls='--', marker='s', ms=5.5, zorder=3)
ax2b.fill_between(steps_ev, nd_glm, ou_glm, color=C_OURS, alpha=0.14, zorder=2)
for s, vo, vn in zip(steps_ev, ou_glm, nd_glm):
    ax2b.text(s, vo + 0.025, f'{vo:.2f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=C_OURS)
    ax2b.text(s, vn - 0.032, f'{vn:.2f}', ha='center', va='top', fontsize=7.1, color='#92400E')
# Put clean summary pill in open top-right white space (above 6.76/6.81)!
ax2b.text(400, 7.08, '5–0 win (200–400); p@8=81.4% @400', ha='right', va='top', fontsize=7.4, fontweight='semibold', color='#1E293B',
          bbox=dict(boxstyle='round,pad=0.2', fc='#F8FAFC', ec='#CBD5E1', lw=0.7))
ax2b.set_xticks(steps_ev)
ax2b.set_xticklabels([str(s) for s in steps_ev], fontsize=8.6)
ax2b.set_ylim(6.54, 7.14)
ax2b.set_xlabel('Checkpoint Step', fontsize=9.2, fontweight='semibold')
ax2b.set_ylabel('GLM-5.4 Quality $\\uparrow$', fontsize=8.8, fontweight='semibold')

fig.savefig(OUT / 'fig4_long400_stability.png', dpi=300, bbox_inches='tight')
fig.savefig(OUT / 'fig4_long400_stability.pdf', bbox_inches='tight')
plt.close(fig)

print('POLISHED_ALL_4_ACL_FIGURES_OK!')
