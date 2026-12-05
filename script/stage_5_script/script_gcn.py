"""run one debugging experiment or a repeatable multi-split gcn comparison"""

import argparse
import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# allow this script to import the project when called directly from the terminal
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader_Node_Classification
from local_code.stage_5_code.Evaluate_Classification import Evaluate_Classification
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Result_Saver import Result_Saver, write_json
from local_code.stage_5_code.Setting_Random_Split import Setting_Random_Split


PAPER_ACCURACY = {'cora': 80.1, 'citeseer': 67.9, 'pubmed': 78.9}


def aggregate_runs(records):
    """each record is one independently drawn split and one model initialization"""
    aggregated = {}
    groups = sorted({(row['dataset'], row.get('train_per_class', 20)) for row in records})
    # average repeats of the same dataset/budget; do not mix label quantities
    for dataset, budget in groups:
        runs = [row for row in records if row['dataset'] == dataset and row.get('train_per_class', 20) == budget]
        metrics = {}
        for key in runs[0]['metrics']:
            if key == 'confusion_matrix':
                continue
            values = np.asarray([run['metrics'][key] for run in runs], dtype=float)
            metrics[key] = {
                'mean': float(values.mean()),
                'sample_standard_deviation': float(values.std(ddof=1)) if len(values) > 1 else None,
                'standard_error': float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None,
            }
        # include the label budget in the name when a dataset has multiple budgets
        key = dataset if sum(name == dataset for name, _ in groups) == 1 else f'{dataset}_labels_{budget}'
        # only the standard architecture, graph, and label budget get a paper reference
        is_reference = budget == 20 and all(
            row.get('hidden_sizes', [16]) == [16] and row.get('graph_mode', 'citations') == 'citations'
            for row in runs
        )
        aggregated[key] = {
            'dataset': dataset, 'train_per_class': budget,
            'runs': len(runs), 'metrics': metrics,
            'paper_random_split_accuracy_percent': PAPER_ACCURACY[dataset] if is_reference else None,
            'accuracy_gap_percentage_points': (
                100 * metrics['accuracy']['mean'] - PAPER_ACCURACY[dataset] if is_reference else None
            ),
            'split_seeds': [run['split_seed'] for run in runs],
            'model_seeds': [run['model_seed'] for run in runs],
        }
    return aggregated


def parse_args():
    """read experiment settings and protect earlier results from being overwritten"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=list(PAPER_ACCURACY), default=['cora'])
    parser.add_argument('--runs', type=int, default=1, help='Independent random splits per dataset')
    parser.add_argument('--train-per-class', nargs='+', type=int, default=[20],
                        help='Label budgets, e.g. 20 40 60; held-out sets stay fixed within each split')
    parser.add_argument('--split-seed', type=int, default=0, help='First split seed; incremented for each run')
    parser.add_argument('--model-seed', type=int, default=0, help='First initialization/dropout seed; incremented per run')
    parser.add_argument('--hidden-sizes', nargs='*', type=int, default=[16],
                        help='One width per hidden layer; pass no values for one graph-convolution layer')
    parser.add_argument('--graph-mode', choices=['citations', 'self-only'], default='citations',
                        help='Self-only replaces normalized adjacency by identity (no citation messages)')
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--l2', type=float, default=5e-4)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=10, help='0 disables early stopping')
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--data-root', type=Path, default=PROJECT_ROOT / 'data/stage_5_data')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'result/stage_5_result/cora_baseline')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}; choose a fresh --output directory')
    return args


def main():
    args = parse_args()
    # collect the completed runs before calculating their average scores
    records = []
    for name in args.datasets:
        # parse and normalize each graph once, then reuse it across runs/budgets
        loader = Dataset_Loader_Node_Classification(dName=name)
        loader.dataset_source_folder_path = args.data_root / name
        graph = loader.load()
        for run in range(args.runs):
            for budget in args.train_per_class:
                # the same run number uses the same split/model seeds at every budget
                split_seed, model_seed = args.split_seed + run, args.model_seed + run
                print(
                    f'\n{name}: {budget} labels/class, run {run + 1}/{args.runs}, '
                    f'split seed={split_seed}, model seed={model_seed}',
                )
                model = Method_GCN(
                    # use this dataset's feature count and topic count for the input and output layers
                    input_size=graph['stats']['features'], num_classes=len(graph['class_names']),
                    hidden_sizes=args.hidden_sizes, dropout=args.dropout, learning_rate=args.learning_rate,
                    l2=args.l2, max_epoch=args.epochs, patience=args.patience, model_seed=model_seed,
                    log_every=args.log_every,
                )
                budget_root = args.output / f'labels_{budget}' if len(args.train_per_class) > 1 else args.output
                # give each dataset, budget, and seed its own result folder
                output_folder = budget_root / name / f'split_{run:03d}_seed_{split_seed}'
                experiment = Setting_Random_Split(split_seed, budget, args.graph_mode)
                # connect the project's loader → setting → model → evaluator → saver
                experiment.prepare(
                    loader, model, Result_Saver(output_folder),
                    Evaluate_Classification(len(graph['class_names'])),
                )
                metrics = experiment.load_run_save_evaluate()
                records.append({
                    # record which experiment these scores came from
                    'dataset': name, 'train_per_class': budget, 'split_seed': split_seed, 'model_seed': model_seed,
                    'hidden_sizes': args.hidden_sizes, 'graph_mode': args.graph_mode,
                    'output_folder': str(output_folder), 'metrics': metrics,
                })
                # keep completed results available even if a later dataset/run fails
                write_json(args.output / 'runs.json', records)
                write_json(args.output / 'comparison.json', aggregate_runs(records))
                print(f"Test accuracy={metrics['accuracy']:.3%}; macro F1={metrics['f1_macro']:.4f}")
    # write a spreadsheet-friendly comparison in addition to detailed json results
    with (args.output / 'comparison.csv').open('w', newline='') as target:
        writer = csv.writer(target)
        writer.writerow([
            'dataset', 'train_per_class', 'runs', 'accuracy_percent',
            'accuracy_standard_error_percentage_points', 'macro_precision',
            'macro_recall', 'macro_f1', 'paper_accuracy_percent', 'gap_percentage_points',
        ])
        for item in aggregate_runs(records).values():
            metrics = item['metrics']
            error = metrics['accuracy']['standard_error']
            writer.writerow([
                item['dataset'], item['train_per_class'], item['runs'], 100 * metrics['accuracy']['mean'],
                # leave the error field empty for a single run, since there is no estimate yet
                '' if error is None else 100 * error,
                metrics['precision_macro']['mean'], metrics['recall_macro']['mean'],
                metrics['f1_macro']['mean'], item['paper_random_split_accuracy_percent'],
                item['accuracy_gap_percentage_points'],
            ])
    print(f'\nComparison saved to {args.output}')


if __name__ == '__main__':
    main()
