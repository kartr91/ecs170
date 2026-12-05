"""plot accuracy versus labeled training papers per class from a completed sweep"""

import argparse
import json
from pathlib import Path


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path, help='comparison.json from script_gcn.py')
    args = parser.parse_args()
    items = list(json.loads(args.comparison.read_text()).values())
    # read completed results: plotting does not train or choose models
    figure, axis = plt.subplots(figsize=(8.5, 5))
    colors = {'cora': '#2563a6', 'citeseer': '#be650f', 'pubmed': '#258353'}
    budgets = sorted({item['train_per_class'] for item in items})
    for dataset in sorted({item['dataset'] for item in items}):
        rows = sorted([item for item in items if item['dataset'] == dataset], key=lambda item: item['train_per_class'])
        axis.plot(
            # put training papers per category on the horizontal axis and mean accuracy on the vertical axis
            [row['train_per_class'] for row in rows],
            [100 * row['metrics']['accuracy']['mean'] for row in rows],
            label=dataset.capitalize(), color=colors.get(dataset), marker='o',
            linewidth=2, markersize=6,
        )
    axis.set(xlabel='Labeled training papers per category', ylabel='Test accuracy (%)',
             # show the actual training-label quantities on the horizontal axis
             xticks=budgets)
    axis.grid(alpha=0.25)
    axis.legend()
    # keep only the axes and their legend; the report supplies surrounding context
    figure.tight_layout()
    path = args.comparison.parent / 'label_budget_accuracy.png'
    figure.savefig(path, dpi=200)
    print(path)
    plt.close(figure)


if __name__ == '__main__':
    # run the plotting steps when this file is launched directly
    main()
