"""Plot per-client label histograms (counts) for a training split.

    python plot_train_data.py                 # the original train.npz
    python plot_train_data.py --train_0.1     # the alpha=0.1 split
    python plot_train_data.py train_0.3.npz   # positional, same thing

One horizontal stacked bar per client: bar length is the client's sample count,
segments are the six activity counts. Clients are grouped by the phone tier from
smartphone_scenario.json and sorted by sample count within tier. Reads the split and
the scenario from the repository root and writes figures/<split>_label_histograms.png.
Needs matplotlib.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent  # repository root: every split lives beside train.npz
FIGURES = ROOT / 'figures'
N_CLASSES = 6
NAMES = ['0 walking', '1 upstairs', '2 downstairs', '3 sitting', '4 standing', '5 lying']
# Categorical palette, fixed slot order; distinguishable under common colour-vision
# deficiencies. Counts are also printed as a table to stdout.
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
TIERS = {'low': '#2a78d6', 'medium': '#eb6834', 'high': '#1baf7a'}


def entropy(counts):
    """Shannon entropy of a label histogram over log(6); max() clears a -0.0."""
    p = counts[counts > 0] / counts.sum()
    return max(0.0, float(-(p * np.log(p)).sum() / np.log(N_CLASSES)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('path', nargs='?', default='train.npz',
                        help='split under --data; may be written --train_0.1')
    parser.add_argument('--data', type=Path, default=ROOT)
    # A name written as an option ('--dirichlet_0.1') is unknown to argparse, so any
    # token that is not one of the real options is turned back into the positional.
    args = parser.parse_args([t[2:] if t.startswith('--') and t.split('=')[0] not in
                              ('--data', '--help') else t for t in sys.argv[1:]])

    name = args.path if args.path.endswith('.npz') else f'{args.path}.npz'
    path = next((p for p in (Path(name), args.data / name, ROOT / name) if p.exists()), None)
    if path is None:
        parser.error(f'no such split: {args.path}')
    tag = path.stem
    with np.load(path, allow_pickle=False) as z:
        y, client_id = z['y'].astype(np.int64), z['client_id'].astype(np.int64)
    profiles = json.loads((args.data / 'smartphone_scenario.json').read_text())['profiles']

    rows = []
    for c in sorted(int(v) for v in np.unique(client_id)):
        profile = profiles.get(str(c), {})
        rows.append((c, profile.get('tier', 'unknown'),
                     profile.get('example_budget_per_participation'),
                     np.bincount(y[client_id == c], minlength=N_CLASSES)))

    # low -> medium -> high, largest client first inside each tier block.
    ordered, ticks, heads, slot = [], [], [], 0.0
    for tier in [t for t in TIERS if any(r[1] == t for r in rows)]:
        heads.append((slot, tier))
        for r in sorted((r for r in rows if r[1] == tier), key=lambda r: -r[3].sum()):
            ordered.append((slot, r))
            ticks.append(slot)
            slot += 1
        slot += 1.5  # gap, leaving room for the next block header

    height = 0.34 * len(rows) + 0.55 * len(heads) + 2.5
    fig, ax = plt.subplots(figsize=(10.5, height))
    for slot_y, (c, tier, cap, k) in ordered:
        left = 0
        for j in range(N_CLASSES):
            ax.barh(slot_y, k[j], left=left, height=.62, color=COLORS[j],
                    edgecolor='white', linewidth=.6, zorder=3)
            left += k[j]
        over = cap is not None and k.sum() > cap
        ax.text(k.sum(), slot_y, f'  {k.sum()}  H={entropy(k):.3f}'
                + ('  over allowance' if over else ''), va='center', fontsize=7.5,
                family='monospace', zorder=4, color='#d03b3b' if over else '#52514e')

    # The y axis is inverted, so a smaller y draws higher: each block header sits
    # just above its first bar, and the rule just above the header.
    for slot_y, tier in heads:
        if slot_y:
            ax.axhline(slot_y - 1.5, color='#e1e0d9', linewidth=1, zorder=1)
        cap = next(r[2] for r in rows if r[1] == tier)
        ax.text(0, slot_y - 0.72, f'{tier} tier · {sum(r[1] == tier for r in rows)} clients'
                + (f' · {cap} ex/participation' if cap else ''), fontsize=8,
                color=TIERS[tier], family='monospace', va='bottom', zorder=4)

    sizes = np.array([r[3].sum() for r in rows])
    ent = np.array([entropy(r[3]) for r in rows])
    ax.set(xlim=(0, sizes.max() * 1.30), ylim=(-1.4, slot - 0.9),
           xlabel='examples', ylabel='client id')
    ax.invert_yaxis()
    ax.set_yticks(ticks, [str(r[0]) for _, r in ordered], fontsize=8, family='monospace')
    ax.xaxis.grid(True, color='#e1e0d9', linewidth=.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#c3c2b7')
    ax.tick_params(length=0, colors='#52514e')
    ax.set_title(f'Per-client label histograms — {tag}', fontsize=12, loc='left',
                 pad=22, fontweight='semibold')
    ax.text(0, 1.012, f'{sizes.sum():,} examples · {len(rows)} clients · '
            f'sizes {sizes.min()}–{sizes.max()} · normalised label entropy '
            f'{ent.min():.3f}–{ent.max():.3f} (1.000 = uniform over 6 classes)',
            transform=ax.transAxes, fontsize=8, color='#52514e', va='bottom')
    # All six classes on one legend row, under the plot.
    ax.legend(handles=[Patch(facecolor=COLORS[j], label=NAMES[j]) for j in range(N_CLASSES)],
              ncol=N_CLASSES, fontsize=8, frameon=False, loc='upper left',
              bbox_to_anchor=(0, -0.055 - 0.75 / height),
              columnspacing=1.1, handlelength=1.3, handletextpad=.5)
    fig.tight_layout()

    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / f'{tag}_label_histograms.png'
    fig.savefig(out, dpi=170, bbox_inches='tight', facecolor='white')
    print(f'wrote {out}')
    for _, (c, tier, _, k) in ordered:
        print(f'  {c:>3} {tier:>6} n={k.sum():>4} H={entropy(k):.3f}  '
              + ' '.join(f'{v:>4}' for v in k))
    g = np.bincount(y, minlength=N_CLASSES)
    print(f'  all        n={g.sum():>4} H={entropy(g):.3f}  ' + ' '.join(f'{v:>4}' for v in g))


if __name__ == '__main__':
    main()
