"""run paired architecture/graph ablations and audit against saved baseline runs"""
import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT_DIR = Path('/Users/kartrathi/ECS 170 AI project/ecs170proj')
sys.path.insert(0, str(PROJECT_DIR))
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader_Node_Classification
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Result_Saver import write_json
from local_code.stage_5_code.Setting_Random_Split import apply_graph_mode, make_label_budget_split

OUT = PROJECT_DIR / 'result/stage_5_result/model_ablations_3_splits'
BASE = PROJECT_DIR / 'result/stage_5_result/label_budget_3_splits/labels_20'
# each variant changes depth, width, or graph connections relative to the baseline
VARIANTS = {
    'baseline': {'hidden_sizes': [16], 'graph_mode': 'citations'},
    'depth1': {'hidden_sizes': [], 'graph_mode': 'citations'},
    'depth3': {'hidden_sizes': [16, 16], 'graph_mode': 'citations'},
    'width8': {'hidden_sizes': [8], 'graph_mode': 'citations'},
    'width32': {'hidden_sizes': [32], 'graph_mode': 'citations'},
    # keep the same two-layer model but remove messages between different papers
    'self_only': {'hidden_sizes': [16], 'graph_mode': 'self-only'},
}


def read(path):
    return json.loads(path.read_text())


def run_experiments():
    """reuse completed variants or train the three datasets with three seeds each"""
    OUT.mkdir(parents=True, exist_ok=True)
    for variant, config in VARIANTS.items():
        if variant == 'baseline':
            continue
        folder = OUT / variant
        if folder.exists():
            # never replace a partial run; it may contain results worth inspecting
            if not (folder / 'comparison.csv').exists() or len(read(folder / 'runs.json')) != 9:
                raise RuntimeError(f'Incomplete run directory: {folder}; preserve and inspect it before retrying')
            print(f'Reusing completed {variant}')
            continue
        # use the ordinary runner so ablations follow the same training procedure
        command = [sys.executable, '-B', str(PROJECT_DIR / 'script/stage_5_script/script_gcn.py'),
                   '--datasets', 'cora', 'citeseer', 'pubmed', '--runs', '3', '--train-per-class', '20',
                   '--hidden-sizes', *map(str, config['hidden_sizes']),
                   '--graph-mode', config['graph_mode'], '--log-every', '200', '--output', str(folder)]
        print(f'Starting {variant}: {config}')
        subprocess.run(command, cwd=PROJECT_DIR, check=True)
        # show that this variant finished before moving on to the next one
        print(f'Completed {variant}')


def audit_and_summarize():
    """recheck saved checkpoints and aggregate metrics without retraining models"""
    rows = []
    for dataset in ['cora', 'citeseer', 'pubmed']:
        loader = Dataset_Loader_Node_Classification(dName=dataset)
        loader.dataset_source_folder_path = PROJECT_DIR / 'data/stage_5_data' / dataset
        graph = apply_graph_mode(loader.load())
        baseline_splits = {}
        # use the baseline settings as the reference for the controlled comparisons
        baseline_config = read(BASE / dataset / 'split_000_seed_0/summary.json')['config']
        for seed in range(3):
            baseline_splits[seed] = make_label_budget_split(graph['y'].numpy(), seed)
        for variant, config in VARIANTS.items():
            records = []
            for seed in range(3):
                # find the saved run for this dataset, variant, and seed
                folder = (BASE if variant == 'baseline' else OUT / variant) / dataset / f'split_{seed:03d}_seed_{seed}'
                summary = read(folder / 'summary.json')
                actual = summary['config']
                # confirm the intended variant and matched data/splits/settings
                assert actual['hidden_sizes'] == config['hidden_sizes']
                assert actual.get('graph_mode', 'citations') == config['graph_mode']
                assert actual['split_seed'] == seed and actual['model_seed'] == seed
                assert actual['train_per_class'] == 20
                assert summary['dataset_stats']['source_sha256'] == graph['stats']['source_sha256']
                for key in ['dropout', 'learning_rate', 'l2', 'max_epoch', 'patience', 'optimizer',
                            # check that initialization, regularization, and checkpoint selection stayed the same
                            'initialization', 'bias', 'l2_scope', 'checkpoint_selection']:
                    assert actual[key] == baseline_config[key], (variant, key)
                data = apply_graph_mode(graph, config['graph_mode'])
                if config['graph_mode'] == 'self-only':
                    adjacency = data['A_hat'].coalesce()
                    # the self-only graph should have exactly one unit-weight diagonal entry per paper
                    assert adjacency._nnz() == len(data['y'])
                    assert torch.equal(adjacency.indices()[0], adjacency.indices()[1])
                    assert torch.all(adjacency.values() == 1)
                # reload the selected weights and independently reproduce predictions
                checkpoint = torch.load(folder / 'best_model.pt', weights_only=True)
                model = Method_GCN(graph['stats']['features'], graph['stats']['classes'],
                                   hidden_sizes=config['hidden_sizes'])
                model.load_state_dict(checkpoint['state_dict'])
                model.eval()
                test = baseline_splits[seed]['test']
                with torch.no_grad():
                    predicted = model(data['X'], data['A_hat'])[test].argmax(1).numpy()
                with (folder / 'predictions.csv').open() as stream:
                    saved = list(csv.DictReader(stream))
                np.testing.assert_array_equal(test, [int(r['row_index']) for r in saved])
                np.testing.assert_array_equal(predicted, [int(r['predicted_index']) for r in saved])
                true_y = data['y'][test].numpy()
                computed = {'accuracy': accuracy_score(true_y, predicted)}
                precision, recall, f1, _ = precision_recall_fscore_support(
                    true_y, predicted, average='macro',
                    labels=list(range(graph['stats']['classes'])), zero_division=0,
                )
                computed.update(precision_macro=precision, recall_macro=recall, f1_macro=f1)
                # compare the newly calculated scores with the scores recorded during the run
                for key, value in computed.items():
                    assert np.isclose(value, summary['metrics'][key], atol=1e-12)
                with (folder / 'history.csv').open() as stream:
                    history = list(csv.DictReader(stream))
                # check that validation loss, rather than test accuracy, selected weights
                best = min(history, key=lambda r: float(r['validation_loss']))
                assert int(best['epoch']) == summary['best_epoch']
                assert np.isclose(float(best['validation_loss']), summary['best_validation_loss'])
                records.append({'seed': seed, 'folder': str(folder), 'metrics': computed,
                                'best_epoch': summary['best_epoch'], 'epochs_completed': summary['epochs_completed'],
                                'parameters': sum(p.numel() for p in model.parameters())})
            # compare the saved run with the baseline before adding it to the summary
            row = {'dataset': dataset, 'variant': variant, **config, 'runs': records}
            # store uncertainty in the raw results even though the plots show means only
            for key in records[0]['metrics']:
                values = np.array([r['metrics'][key] for r in records])
                row[key + '_mean'] = float(values.mean())
                row[key + '_sem'] = float(values.std(ddof=1) / np.sqrt(len(records)))
            rows.append(row)
    write_json(OUT / 'ablation_results.json', rows)
    with (OUT / 'ablation_results.csv').open('w', newline='') as stream:
        fields = ['dataset', 'variant', 'accuracy_mean', 'accuracy_sem', 'precision_macro_mean',
                  'recall_macro_mean', 'f1_macro_mean']
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot(rows):
    """draw mean accuracy for each ablation; no error bars or outer titles"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [('Graph-convolution depth', ['depth1', 'baseline', 'depth3'], ['1 layer', '2 layers', '3 layers']),
              ('Hidden-layer size', ['width8', 'baseline', 'width32'], ['8 units', '16 units', '32 units']),
              ('Citation connections', ['self_only', 'baseline'], ['Self only', 'Citations'])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for ax, (axis_label, variants, labels) in zip(axes, panels):
        for dataset, color in [('cora', '#276FBF'), ('citeseer', '#C96C13'), ('pubmed', '#24895F')]:
            selected = [next(r for r in rows if r['dataset'] == dataset and r['variant'] == v) for v in variants]
            ax.plot(range(len(variants)), [100 * row['accuracy_mean'] for row in selected],
                    color=color, label=dataset.capitalize(), marker='o', linewidth=2)
        ax.set(xlabel=axis_label, xticks=range(len(variants)), xticklabels=labels,
               ylabel='Test accuracy (%)', ylim=(0, 100))
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc='lower left')
    fig.savefig(OUT / 'model_ablations.png', dpi=220)
    # close the figure once its image has been saved
    plt.close(fig)


if __name__ == '__main__':
    run_experiments()
    results = audit_and_summarize()
    plot(results)
    print('All 54 comparisons audited; 45 new runs completed.')
