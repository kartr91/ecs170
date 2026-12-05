"""save one run without replacing an existing experiment directory"""

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch

from local_code.base_class.result import result


def json_value(value):
    """convert numpy arrays/scalars into values the json writer understands"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    # convert values inside lists and tuples too, since they may contain numpy scalars
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def write_json(path, value):
    with Path(path).open('w') as target:
        json.dump(json_value(value), target, indent=2)
        target.write('\n')


class Result_Saver(result):
    def __init__(self, output_folder):
        super().__init__('Stage 5 results', '')
        self.output_folder = Path(output_folder)

    def save(self):
        self.output_folder.mkdir(parents=True, exist_ok=False)
        data = self.data
        summary = {key: data[key] for key in (
            'config', 'dataset_stats', 'class_names', 'best_epoch', 'epochs_completed',
            'best_validation_loss', 'test_loss', 'stopping_reason', 'elapsed_seconds', 'metrics',
        )}
        # record when this run was saved
        summary['created_utc'] = datetime.now(timezone.utc).isoformat()
        # record settings, data , and library versions for reproducibility
        summary['split_sizes'] = {name: len(indices) for name, indices in data['split'].items()}
        summary['runtime'] = {
            'python': platform.python_version(), 'torch': str(torch.__version__),
            'numpy': np.__version__, 'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__,
            'platform': platform.platform(),
        }
        # explain what the saved losses include so they are not confused with the training objective
        summary['loss_curves'] = 'Train/validation cross entropy after each update, dropout off; no L2 included'
        write_json(self.output_folder / 'summary.json', summary)
        # save the epoch-by-epoch history separately from the compact summary
        with (self.output_folder / 'history.csv').open('w', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=list(data['history'][0]))
            writer.writeheader()
            writer.writerows(data['history'])

        classes = data['class_names']
        # keep both numeric indices and original ids/topic names for inspection
        with (self.output_folder / 'predictions.csv').open('w', newline='') as target:
            writer = csv.writer(target)
            writer.writerow([
                'row_index', 'node_id', 'true_index', 'predicted_index', 'true_class', 'predicted_class',
            ])
            for index, actual, predicted in zip(data['split']['test'], data['true_y'], data['pred_y']):
                writer.writerow([
                    index, data['node_ids'][index], actual, predicted, classes[actual], classes[predicted],
                ])
        # keep selected weights so the report's predictions can be reproduced
        torch.save({
            'state_dict': data['state_dict'], 'config': data['config'],
            'class_names': classes, 'best_epoch': data['best_epoch'],
            'dataset_stats': data['dataset_stats'],
        }, self.output_folder / 'best_model.pt')
        print(f'Results saved to {self.output_folder}')
