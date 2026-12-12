"""Report figures from the final evaluation numbers.

Every number is copied from `checkpoints/executed/evaluate_detectors.ipynb` (test split unless
noted) into the RESULTS block below, so figures can be regenerated without a GPU. After a new
evaluation run, update the block and rerun:

    uv run python scripts/make_report_figures.py

Writes reports/figures/fig*.png (300 dpi). Colors: one fixed hue per model, validated for
color-vision deficiency; at most three hues in one chart, and every series is also named in text.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / 'reports' / 'figures'

# ------------------------------------------------------------------ results (from the notebook)
TEST_WHALES, VAL_WHALES = 54, 59

# Section 4 "whales only": whale AP [CI], and at the 'find' cutoff recall [CI], FA/km2 [CI].
MAIN = {
    'Blob baseline\n(no training)': dict(
        ap=(0.10, 0.03, 0.26), rec=(0.48, 0.31, 0.64), fa=(25.5, 7.9, 41.9)
    ),
    'Faster R-CNN': dict(ap=(0.47, 0.29, 0.66), rec=(0.44, 0.27, 0.63), fa=(1.3, 0.5, 2.4)),
    'Conditional DETR': dict(ap=(0.46, 0.29, 0.64), rec=(0.44, 0.25, 0.65), fa=(0.7, 0.2, 1.6)),
    'Faster R-CNN\n(RGB+NIR)': dict(
        ap=(0.52, 0.37, 0.70), rec=(0.59, 0.45, 0.76), fa=(3.8, 2.6, 5.4)
    ),
    'Ensemble\n(soft vote)': dict(
        ap=(0.54, 0.37, 0.72), rec=(0.57, 0.41, 0.77), fa=(2.3, 1.2, 4.0)
    ),
}

# Section 13: whale AP per training seed (val, test).
SEEDS = {
    'RGB': {42: (0.442, 0.466), 1: (0.449, 0.512), 2: (0.434, 0.401)},
    'RGB, first\nlayer trained': {42: (0.402, 0.463), 1: (0.434, 0.531), 2: (0.427, 0.512)},
    'RGB+NIR': {42: (0.409, 0.519), 1: (0.396, 0.441), 2: (0.426, 0.501)},
}
# Joe's RGB+NIR run (seed 42, other machine): section 13's 'other machine' row.
JOE = (0.491, 0.546)

# Paired differences [95% CI], each at its own 'find' cutoff (sections 11, 12, 12b).
PAIRED = {
    'Weather augmentation\n(DETR: with - without)': dict(
        ap=(-0.003, -0.083, 0.067), rec=(0.037, -0.082, 0.152), fa=(-0.63, -1.30, -0.10)
    ),
    'NIR input\n(Faster R-CNN: RGB+NIR - RGB)': dict(
        ap=(0.053, -0.089, 0.173), rec=(0.148, 0.058, 0.261), fa=(2.51, 1.23, 3.91)
    ),
    'Soft-vote ensemble\n(ensemble - Faster R-CNN)': dict(
        ap=(0.071, -0.002, 0.133), rec=(0.130, 0.024, 0.261), fa=(1.09, 0.50, 1.89)
    ),
}

# Section 15 learning curve (validation split; one run per point).
CURVE = dict(
    whales=[58, 99, 151, 227],
    train_whale_ap=[0.709, 0.602, 0.664, 0.796],
    val_whale_ap=[0.297, 0.335, 0.385, 0.442],
    val_boat_ap=[0.925, 0.926, 0.922, 0.940],
)

# Section 13b: test whale AP of single models and of soft-vote ensembles built from them.
ENSEMBLE_CHECK = {
    'Faster R-CNN alone\n(3 seeds)': [0.466, 0.512, 0.401],
    'DETR alone\n(1 run)': [0.456],
    'CNN + CNN\n(3 seed pairs)': [0.528, 0.489, 0.494],
    'CNN + DETR\n(3 pairs)': [0.536, 0.556, 0.504],
}

# Sections 7-8: whale recall at the 'find' cutoff by subgroup (test), with whale counts.
CONDITIONS = {
    'Calm water': (31, {'Faster R-CNN': 0.61, 'Conditional DETR': 0.55, 'Ensemble': 0.71}),
    'Medium-rough water': (21, {'Faster R-CNN': 0.19, 'Conditional DETR': 0.29, 'Ensemble': 0.38}),
    'Certain whale (2)': (13, {'Faster R-CNN': 0.69, 'Conditional DETR': 0.54, 'Ensemble': 0.69}),
    'Likely whale (1)': (41, {'Faster R-CNN': 0.37, 'Conditional DETR': 0.41, 'Ensemble': 0.54}),
    'Possible whale (0)*': (
        279,
        {'Faster R-CNN': 0.32, 'Conditional DETR': 0.33, 'Ensemble': 0.53},
    ),
}

# ------------------------------------------------------------------ style
COLOR = {
    'Faster R-CNN': '#257de0',
    'Conditional DETR': '#f47230',
    'Ensemble': '#00b894',
    'RGB+NIR': '#ee7fac',
    'RGB': '#257de0',
    'RGB, first\nlayer trained': '#257de0',  # same input as RGB, so same hue; named on the axis
}
INK, INK2, GRID, BASE = '#191919', '#666666', '#e6e6e6', '#9c9c9c'

plt.rcParams.update(
    {
        'font.size': 9,
        'axes.titlesize': 9.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9,
        'axes.edgecolor': BASE,
        'axes.labelcolor': INK,
        'xtick.color': INK2,
        'ytick.color': INK2,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.color': GRID,
        'grid.linewidth': 0.6,
        'axes.axisbelow': True,
        'legend.frameon': False,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'figure.facecolor': 'white',
    }
)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f'wrote {OUT / name}')


def model_color(label):
    if 'NIR' in label:
        return COLOR['RGB+NIR']
    for k in ['Faster R-CNN', 'Conditional DETR', 'Ensemble']:
        if label.startswith(k):
            return COLOR[k]
    return BASE


# ------------------------------------------------------------------ fig 1: pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis('off')

    def box(x, y, w, h, title, body, fc='#f5f5f5', ec=BASE):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1', fc=fc, ec=ec, lw=0.8
            )
        )
        ax.text(
            x + w / 2,
            y + h - 1.2,
            title,
            ha='center',
            va='top',
            fontsize=7.0,
            fontweight='bold',
            color=INK,
        )
        ax.text(
            x + w / 2,
            y + h - 4.6,
            body,
            ha='center',
            va='top',
            fontsize=6.2,
            color=INK2,
            linespacing=1.3,
        )

    def arrow(x0, y0, x1, y1):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, color=INK2, lw=0.8
            )
        )

    cols = [
        (0.5, '1  Data'),
        (21, '2  Inputs'),
        (41.5, '3  Detectors'),
        (62, '4  Cutoffs'),
        (82.5, '5  Test'),
    ]
    W = 17
    for x, t in cols:
        ax.text(
            x + W / 2, 47.5, t, ha='center', va='top', fontsize=7.6, color=INK2, fontweight='bold'
        )

    box(
        0.5,
        1,
        W,
        42,
        'SkySat imagery',
        'West Maui, 2021-23\n0.5 m/px, 4 bands\n(B, G, R, NIR)\n\npoint labels:\nwhale (certainty\n'
        '0-2) and boat\n\n1,963 chips of\n500 x 500 px',
    )
    box(
        21,
        23,
        W,
        20,
        'Grouped split',
        'overlapping chips\nfrom one day stay\nin one split\n\ntrain 1,400 chips\n'
        'val 283 | test 280',
    )
    box(
        21,
        1,
        W,
        19,
        'Model inputs',
        'point -> 32 px box\nper-band stretch\n(fit on train)\nflips, rot90,\nweather augment.',
    )
    box(
        41.5,
        30,
        W,
        13,
        'Faster R-CNN',
        'CNN, ResNet-50 FPN\nCOCO-pretrained\nOptuna, 15 trials',
        fc='#eaf2fc',
        ec=COLOR['Faster R-CNN'],
    )
    box(
        41.5,
        15,
        W,
        13,
        'Conditional DETR',
        'transformer, R-50\nCOCO-pretrained\nOptuna, 15 trials',
        fc='#fef0e8',
        ec=COLOR['Conditional DETR'],
    )
    box(
        41.5,
        1,
        W,
        11,
        'Soft-vote ensemble',
        'combines the two\nmodels above\n(no training)',
        fc='#e6f8f4',
        ec=COLOR['Ensemble'],
    )
    box(
        62,
        1,
        W,
        42,
        'Operating points',
        'set on validation\n(59 whales)\n\nfind: best F2\n(recall weighted\n4x precision)\n\n'
        'review: most whales\nfound within 16\nfalse alarms/km2\n\n'
        'count: predicted\ntotal = true total',
    )
    box(
        82.5,
        1,
        W,
        42,
        'Evaluation',
        'test split: 280 chips\n17.5 km2, 54 whales\nscored once\n\nhit = detection\n'
        'within 10 m\n\nAP, recall, precision,\nfalse alarms / km2\n\n95% bootstrap CI\n'
        'over locations',
    )

    arrow(18, 30, 20.6, 33)
    arrow(18, 14, 20.6, 10.5)
    arrow(38.5, 33, 41.1, 36)
    arrow(38.5, 10.5, 41.1, 21)
    for y in (36, 21.5, 6.5):
        arrow(59.0, y, 61.6, y)
    arrow(79.5, 22, 82.1, 22)
    save(fig, 'fig1_pipeline.png')


# ------------------------------------------------------------------ fig 2: main whale results
def fig_main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.0), gridspec_kw={'width_ratios': [1, 1.15]})
    names = list(MAIN)
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        v, lo, hi = MAIN[n]['ap']
        c = model_color(n)
        a.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle='round')
        a.plot(v, yi, 'o', ms=7, color=c, mec='white', mew=1.2)
        a.text(hi + 0.02, yi, f'{v:.2f}', va='center', fontsize=8, color=INK)
    a.set_yticks(y, names)
    a.set_xlim(0, 0.9)
    a.set_xlabel('whale AP (95% CI)')
    a.set_title(f'a) Whale AP, test split ({TEST_WHALES} whales)', loc='left')
    a.grid(axis='y', visible=False)

    # label offsets in points (dx, dy, ha) chosen so labels don't collide
    offsets = {
        'Blob baseline (no training)': (0, -20, 'center'),
        'Faster R-CNN': (6, -13, 'left'),
        'Conditional DETR': (-6, -13, 'right'),
        'Faster R-CNN (RGB+NIR)': (6, 10, 'left'),
        'Ensemble (soft vote)': (-6, 10, 'right'),
    }
    for n in names:
        v = MAIN[n]
        c = model_color(n)
        (r, rlo, rhi), (f, flo, fhi) = v['rec'], v['fa']
        b.plot([flo, fhi], [r, r], color=c, lw=1.1, alpha=0.45)
        b.plot([f, f], [rlo, rhi], color=c, lw=1.1, alpha=0.45)
        b.plot(f, r, 'o', ms=7, color=c, mec='white', mew=1.2, zorder=3)
        label = n.replace('\n', ' ')
        dx, dy, ha = offsets[label]
        b.annotate(
            n if 'Blob' in n else label,
            (f, r),
            xytext=(dx, dy),
            textcoords='offset points',
            fontsize=7.2,
            color=INK,
            ha=ha,
            va='center',
            zorder=4,
            bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.85),
        )
    b.set_xscale('log')
    b.set_xlim(0.15, 60)
    b.set_ylim(0, 1)
    b.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20, 50], ['0.2', '0.5', '1', '2', '5', '10', '20', '50'])
    b.set_xlabel('whale false alarms per km² (log scale)')
    b.set_ylabel('whale recall')
    b.set_title("b) At the 'find' cutoff chosen on validation", loc='left')
    b.text(
        0.17, 0.96, 'better: up and to the left; lines = 95% CI', fontsize=6.8, color=INK2, va='top'
    )
    fig.tight_layout()
    save(fig, 'fig2_whale_results.png')


# ------------------------------------------------------------------ fig 3: learning curve
def fig_learning_curve():
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    w = CURVE['whales']
    c = COLOR['Faster R-CNN']
    ax.plot(w, CURVE['train_whale_ap'], '--o', color=c, lw=1.6, ms=5, mfc='white')
    ax.plot(w, CURVE['val_whale_ap'], '-o', color=c, lw=2, ms=6, mec='white')
    ax.plot(w, CURVE['val_boat_ap'], '-o', color=BASE, lw=1.6, ms=5, mec='white')
    ax.text(
        w[-1] + 7,
        CURVE['train_whale_ap'][-1],
        'whale, training chips',
        va='center',
        fontsize=7.5,
        color=INK,
    )
    ax.text(
        w[-1] + 7,
        CURVE['val_whale_ap'][-1],
        f'whale, validation\n({VAL_WHALES} whales)',
        va='center',
        fontsize=7.5,
        color=INK,
    )
    ax.text(
        w[-1] + 7,
        CURVE['val_boat_ap'][-1],
        'boat, validation',
        va='center',
        fontsize=7.5,
        color=INK2,
    )
    for i, (x, v) in enumerate(zip(w, CURVE['val_whale_ap'])):
        last = i == len(w) - 1
        ax.text(
            x - 6 if last else x,
            v - 0.065,
            f'{v:.2f}',
            ha='right' if last else 'center',
            fontsize=7,
            color=INK,
        )
    ax.annotate(
        '',
        xy=(w[-1] - 4, CURVE['val_whale_ap'][-1] + 0.03),
        xytext=(w[-1] - 4, CURVE['train_whale_ap'][-1] - 0.03),
        arrowprops=dict(arrowstyle='<->', color=INK2, lw=0.8),
    )
    ax.text(w[-1] - 9, 0.62, 'train-val\ngap', ha='right', va='center', fontsize=7, color=INK2)
    ax.set_xlim(40, 340)
    ax.set_xticks(w, [f'{x}\n({p})' for x, p in zip(w, ['25%', '50%', '75%', '100%'])])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('labeled whales in training (share of training locations)')
    ax.set_ylabel('AP (one run per point)')
    ax.set_title('Faster R-CNN learning curve', loc='left')
    fig.tight_layout()
    save(fig, 'fig3_learning_curve.png')


# ------------------------------------------------------------------ fig 4: seed spread
def fig_seeds():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    nir = list(SEEDS).index('RGB+NIR')
    for ax, idx, title in [
        (axes[0], 0, f'a) Validation ({VAL_WHALES} whales)'),
        (axes[1], 1, f'b) Test ({TEST_WHALES} whales)'),
    ]:
        for xi, (model, runs) in enumerate(SEEDS.items()):
            c = COLOR[model]
            vals = [v[idx] for v in runs.values()]
            ax.plot([xi - 0.22, xi + 0.22], [np.mean(vals)] * 2, color=INK, lw=1.4)
            for j, v in zip([-0.08, 0.0, 0.08], runs.values()):
                ax.plot(xi + j, v[idx], 'o', ms=7, color=c, mec='white', mew=1.2)
            ax.text(
                xi + 0.25,
                np.mean(vals),
                f'mean {np.mean(vals):.2f}\n± {np.std(vals, ddof=1):.2f}',
                va='center',
                fontsize=7,
                color=INK,
            )
        ax.plot(nir, JOE[idx], 'D', ms=6.5, mfc='white', mec=COLOR['RGB+NIR'], mew=1.6)
        ax.text(
            nir,
            JOE[idx] + 0.014,
            'earlier run,\nother machine',
            ha='center',
            va='bottom',
            fontsize=6.8,
            color=INK2,
        )
        ax.set_xticks(range(len(SEEDS)), list(SEEDS))
        ax.set_xlim(-0.4, 2.85)
        ax.set_title(title, loc='left')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('whale AP (Faster R-CNN)')
    axes[0].set_ylim(0.3, 0.62)
    handles = [
        Line2D([], [], marker='o', ls='', color=BASE, mec='white', ms=7, label='one training seed'),
        Line2D([], [], color=INK, lw=1.4, label='mean of 3 seeds (± SD)'),
        Line2D(
            [], [], marker='D', ls='', mfc='white', mec=BASE, ms=6, label='same seed, other machine'
        ),
    ]
    fig.legend(
        handles=handles, loc='lower center', ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.06)
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, 'fig4_seed_spread.png')


# ------------------------------------------------------------------ fig 5: paired comparisons
# Two ablations (weather, NIR) and one method comparison (ensemble), same paired design.
def fig_paired():
    metrics = [
        ('ap', 'Whale AP', '{:+.2f}'),
        ('rec', "Whale recall ('find')", '{:+.2f}'),
        ('fa', "Whale false alarms/km² ('find')", '{:+.1f}'),
    ]
    names = list(PAIRED)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, (key, label, f) in zip(axes, metrics):
        ax.axvline(0, color=INK2, lw=0.9)
        for yi, n in zip(y, names):
            v, lo, hi = PAIRED[n][key]
            sig = lo > 0 or hi < 0
            ax.plot([lo, hi], [yi, yi], color=INK, lw=1.8, solid_capstyle='round')
            ax.plot(v, yi, 'o', ms=7, mew=1.4, color=INK, mfc=INK if sig else 'white')
            txt = f.format(v) if abs(v) >= 0.005 else '0.00'
            ax.text(v, yi + 0.24, txt, ha='center', fontsize=7, color=INK)
        ax.set_title(label, loc='left', fontsize=8.5)
        ax.set_xlabel('difference')
        ax.grid(axis='y', visible=False)
        span = max(abs(PAIRED[n][key][i]) for n in names for i in (1, 2)) * 1.15
        ax.set_xlim(-span, span)
    axes[0].set_yticks(y, names)
    axes[0].set_ylim(-0.6, len(names) - 0.35)
    fig.text(
        0.01,
        -0.04,
        f'Paired differences on the test split ({TEST_WHALES} whales), 95% bootstrap CI over '
        'locations. Filled dot: interval excludes 0. One training seed per arm.',
        fontsize=7,
        color=INK2,
    )
    fig.tight_layout()
    save(fig, 'fig5_paired_comparisons.png')


# ------------------------------------------------------------------ fig 6: conditions
def fig_conditions():
    models = ['Faster R-CNN', 'Conditional DETR', 'Ensemble']
    dodge = {'Faster R-CNN': 0.18, 'Conditional DETR': 0.0, 'Ensemble': -0.18}
    rows = list(CONDITIONS)
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        _, vals = CONDITIONS[r]
        for m in models:
            ax.plot([0, vals[m]], [yi + dodge[m]] * 2, color=GRID, lw=1, zorder=1)
            ax.plot(
                vals[m], yi + dodge[m], 'o', ms=7, color=COLOR[m], mec='white', mew=1.2, zorder=3
            )
            ax.text(
                vals[m] + 0.02,
                yi + dodge[m],
                f'{vals[m]:.2f}',
                va='center',
                fontsize=6.5,
                color=INK2,
            )
    ax.set_yticks(y, [f'{r}  (n={CONDITIONS[r][0]})' for r in rows])
    ax.axhline(2.5, color=BASE, lw=0.6)
    ax.text(0.01, 4.42, 'water', ha='left', fontsize=7, color=INK2, style='italic')
    ax.text(
        0.01,
        2.42,
        'annotator certainty',
        ha='left',
        va='top',
        fontsize=7,
        color=INK2,
        style='italic',
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(rows) - 0.4)
    ax.set_xlabel("whale recall at the 'find' cutoff")
    ax.set_title('Where whales are found (test split)', loc='left')
    ax.grid(axis='y', visible=False)
    handles = [
        Line2D([], [], marker='o', ls='', color=COLOR[m], mec='white', ms=7, label=m)
        for m in models
    ]
    ax.legend(
        handles=handles,
        loc='center left',
        bbox_to_anchor=(1.01, 0.5),
        fontsize=7.5,
        title='top to bottom\nin each row',
        title_fontsize=6.8,
    )
    fig.text(
        0.01,
        -0.02,
        "* 'Possible' whales: separate chips never trained on, not part of the "
        f'{TEST_WHALES} test whales. Subgroups are small; read as patterns.',
        fontsize=6.8,
        color=INK2,
    )
    fig.tight_layout()
    save(fig, 'fig6_conditions.png')


# ------------------------------------------------------------------ fig 7: soft vote schematic
def fig_soft_vote():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    titles = ['1) Faster R-CNN detections', '2) DETR detections', '3) Soft vote']
    fr = [(30, 55, 0.80), (33, 51, 0.30), (72, 28, 0.60)]
    dt = [(36, 52, 0.40), (70, 75, 0.50)]
    fused = [
        (32, 53, 0.60, 'both models:\n(0.80 + 0.40) / 2'),
        (70, 75, 0.25, 'DETR only:\n0.50 / 2'),
        (72, 28, 0.30, 'Faster R-CNN only:\n0.60 / 2'),
    ]
    for ax, t in zip(axes, titles):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(BASE)
        ax.set_facecolor('#f3f6f9')
        ax.set_title(t, loc='left', fontsize=8.5)
    for x, y, s in fr:
        axes[0].plot(x, y, 's', ms=10, mfc='none', mec=COLOR['Faster R-CNN'], mew=1.6)
        axes[0].text(
            x + 7, y + (3 if s == 0.80 else -3), f'{s:.2f}', va='center', fontsize=7.5, color=INK
        )
    axes[0].text(
        4, 8, 'two boxes on one whale:\nonly the best one counts', fontsize=6.8, color=INK2
    )
    for x, y, s in dt:
        axes[1].plot(x, y, 'D', ms=9, mfc='none', mec=COLOR['Conditional DETR'], mew=1.6)
        axes[1].text(x + 7, y, f'{s:.2f}', va='center', fontsize=7.5, color=INK)
    for x, y, s, why in fused:
        axes[2].add_patch(Circle((x, y), 10, fc='none', ec=BASE, lw=0.8, ls='--'))
        axes[2].plot(x, y, 'o', ms=8, color=COLOR['Ensemble'], mec='white', mew=1.2)
        axes[2].text(x, y + 13, f'{s:.2f}', ha='center', fontsize=7.5, color=INK, fontweight='bold')
        axes[2].text(x, y - 13, why, ha='center', va='top', fontsize=6.2, color=INK2)
    fig.text(0.68, 0.02, 'dashed circle: 10 m, the scoring match radius', fontsize=6.6, color=INK2)
    fig.tight_layout()
    save(fig, 'fig7_soft_vote.png')


# ------------------------------------------------------------------ fig 8: ensemble check
def fig_ensemble_check():
    style = {
        'Faster R-CNN alone': dict(color=COLOR['Faster R-CNN'], mfc=COLOR['Faster R-CNN']),
        'DETR alone': dict(color=COLOR['Conditional DETR'], mfc=COLOR['Conditional DETR']),
        'CNN + CNN': dict(color=COLOR['Ensemble'], mfc='white'),
        'CNN + DETR': dict(color=COLOR['Ensemble'], mfc=COLOR['Ensemble']),
    }
    names = list(ENSEMBLE_CHECK)
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        vals = ENSEMBLE_CHECK[n]
        st = style[n.split('\n')[0]]
        if len(vals) > 1:
            ax.plot(
                [min(vals), max(vals)], [yi, yi], color=GRID, lw=4, solid_capstyle='round', zorder=1
            )
            m = np.mean(vals)
            ax.plot([m, m], [yi - 0.25, yi + 0.25], color=INK, lw=1.4, zorder=2)
            ax.text(max(vals) + 0.012, yi, f'mean {m:.2f}', va='center', fontsize=7.2, color=INK)
        else:
            ax.text(vals[0] + 0.012, yi, f'{vals[0]:.2f}', va='center', fontsize=7.2, color=INK)
        for v in vals:
            ax.plot(v, yi, 'o', ms=7.5, mec=st['color'], mfc=st['mfc'], mew=1.6, zorder=3)
    ax.set_yticks(y, names)
    ax.set_xlim(0.36, 0.62)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel(f'whale AP, test split ({TEST_WHALES} whales)')
    ax.set_title('Soft voting raises and steadies whale AP', loc='left')
    ax.grid(axis='y', visible=False)
    fig.tight_layout()
    save(fig, 'fig8_ensemble_check.png')


if __name__ == '__main__':
    fig_pipeline()
    fig_main()
    fig_learning_curve()
    fig_seeds()
    fig_paired()
    fig_conditions()
    fig_soft_vote()
    fig_ensemble_check()
