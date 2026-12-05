"""plot the three baseline training curves as a final png report image"""

import csv
import json
from pathlib import Path

PROJECT_DIR = Path('/Users/kartrathi/ECS 170 AI project/ecs170proj')
OUT = PROJECT_DIR / 'result/stage_5_result/report_figures'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    # reuse completed runs; this script does not train models or package source code
    OUT.mkdir(parents=True, exist_ok=True)
    results = PROJECT_DIR / 'result/stage_5_result/label_budget_3_splits'
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.65), constrained_layout=True)
    for ax, dataset in zip(axes, ['cora', 'citeseer', 'pubmed']):
        run = results / 'labels_20' / dataset / 'split_000_seed_0'
        with (run / 'history.csv').open() as stream:
            # read the per-epoch measurements that will become the loss curves
            history = list(csv.DictReader(stream))
        summary = json.loads((run / 'summary.json').read_text())
        epochs = [int(r['epoch']) for r in history]
        ax.plot(epochs, [float(r['train_loss']) for r in history], label='Training', color='#276FBF', linewidth=2)
        ax.plot(epochs, [float(r['validation_loss']) for r in history], label='Validation', color='#DE7731', linewidth=2)
        ax.axvline(summary['best_epoch'], color='#555555', linestyle=':', label='Selected epoch')
        ax.set(title=dataset.capitalize() if dataset != 'pubmed' else 'Pubmed', xlabel='Epoch', ylabel='Cross-entropy loss')
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    fig.savefig(OUT / 'training_convergence.png', dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
