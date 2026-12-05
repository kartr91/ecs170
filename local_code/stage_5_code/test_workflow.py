"""check graph preprocessing, split isolation, and checkpoint round trips"""

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_DIR = Path('/Users/kartrathi/ECS 170 AI project/ecs170proj')
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import scipy.sparse as sp
import torch

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader_Node_Classification
from local_code.stage_5_code.Evaluate_Classification import Evaluate_Classification
from local_code.stage_5_code.Method_GCN import GCN, Method_GCN
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Setting_Random_Split import make_random_split, make_label_budget_split, apply_graph_mode
from script.stage_5_script.script_gcn import aggregate_runs


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        # a tiny temporary graph makes these checks fast and independent of datasets
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        rows = [f'{100 + index} {index % 3} 1 {index % 2} '
                f'{"alpha" if index % 2 == 0 else "zeta"}\n' for index in range(8)]
        rows[0] = '100 0 0 0 alpha\n'
        (self.folder / 'node').write_text(''.join(rows))
        (self.folder / 'link').write_text('100 101\n100 101\n101 100\n101 102\n102 103\n103 104\n104 105\n105 106\n100 100\n')
        with contextlib.redirect_stdout(io.StringIO()):
            self.loader = Dataset_Loader_Node_Classification(dName='fixture')
            self.loader.dataset_source_folder_path = self.folder
            self.loaded = self.loader.load()
            self.data = apply_graph_mode(self.loaded)
        self.data['split'] = {name: torch.tensor(indices) for name, indices in {
            'train': [0, 1], 'validation': [2, 3], 'test': [4, 5], 'unlabeled': [6, 7],
        }.items()}
        torch.set_num_threads(1)

    def tearDown(self):
        self.temporary.cleanup()

    def fit(self, data):
        # fixed initialization and a short run let tests compare exact outcomes
        model = Method_GCN(3, 2, max_epoch=6, patience=0, model_seed=17, log_every=100)
        model.data = data
        model.config['split_seed'] = 9
        with contextlib.redirect_stdout(io.StringIO()):
            return model.run()

    def test_normalization_handles_duplicates_self_loops_and_isolated_nodes(self):
        raw = sp.coo_matrix(([1., 1., 1., 1.], ([0, 0, 1, 0], [1, 1, 0, 0])), shape=(3, 3))
        adjacency, edges = self.loader.prepare_adjacency(raw)
        expected = np.array([[0.5, 0.5, 0], [0.5, 0.5, 0], [0, 0, 1]])
        np.testing.assert_allclose(adjacency.to_dense().numpy(), expected, atol=1e-7)
        self.assertEqual(edges, 1)
        self.assertTrue(adjacency.is_coalesced())

    # instructor loader interface and helpers
    def test_instructor_loader_interface_and_helpers(self):
        graph = self.loaded['graph']
        self.assertEqual(self.loaded['train_test_val'], {})
        self.assertEqual(graph['node']['100'], 0)
        self.assertEqual(graph['utility']['reverse_idx'][0], '100')
        self.assertEqual(graph['edge'].shape[1], 2)
        self.assertIs(self.data['X'], graph['X'])
        self.assertIs(self.data['A_hat'], graph['utility']['A'])
        self.assertIs(self.loader.load(), self.loaded)
        np.testing.assert_array_equal(
            self.loader.encode_onehot(['zeta', 'alpha']), [[0, 1], [1, 0]],
        )

    # self only removes all neighbor influence without mutating loader
    def test_self_only_removes_all_neighbor_influence_without_mutating_loader(self):
        original = self.data['A_hat'].clone()
        data = apply_graph_mode(self.data, 'self-only')
        torch.testing.assert_close(data['A_hat'].to_dense(), torch.eye(8))
        self.assertIs(data['X'], self.data['X'])
        self.assertIs(data['y'], self.data['y'])
        torch.testing.assert_close(self.data['A_hat'], original)
        model = GCN(3, 2, dropout=0).eval()
        modified = data['X'].clone()
        modified[1:] += 10
        with torch.no_grad():
            before = model(data['X'], data['A_hat'])
            # changing other papers should not affect this paper in the self-only model
            after = model(modified, data['A_hat'])
        torch.testing.assert_close(before[0], after[0])

    def test_depth_variants_match_explicit_one_and_three_layer_computation(self):
        x, a = self.data['X'], self.data['A_hat']
        # try the depth and width variants against the same explicit matrix calculation
        for widths in ([], [8], [32], [16, 16]):
            model = GCN(3, 2, widths, dropout=0).eval()
            expected = x
            for index, layer in enumerate(model.layers):
                expected = a @ (expected @ layer.weight)
                if index + 1 < len(model.layers):
                    # apply relu to the hidden layers in the reference calculation too
                    expected = torch.relu(expected)
            torch.testing.assert_close(model(x, a), expected)
            self.assertEqual(len(model.layers), len(widths) + 1)

    def test_loader_preserves_ids_classes_zero_rows_and_feature_sums(self):
        self.assertEqual(self.data['class_names'], ['alpha', 'zeta'])
        self.assertEqual(self.data['node_ids'][0], '100')
        self.assertEqual(self.data['stats']['nodes'], 8)
        np.testing.assert_allclose(self.data['X'].sum(1).numpy(), [0, 1, 1, 1, 1, 1, 1, 1])
        self.assertTrue(torch.isfinite(self.data['A_hat'].values()).all())

    def test_splits_are_balanced_disjoint_complete_and_repeatable(self):
        labels = np.repeat(np.arange(3), 600)
        first = make_random_split(labels, 12)
        second = make_random_split(labels, 12)
        # the same seed should select exactly the same papers in every split
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]))
        combined = np.concatenate([indices.numpy() for indices in first.values()])
        np.testing.assert_array_equal(np.sort(combined), np.arange(1800))
        np.testing.assert_array_equal(np.bincount(labels[first['train'].numpy()]), [20, 20, 20])
        self.assertEqual(len(first['validation']), 500)
        self.assertEqual(len(first['test']), 1000)
        self.assertFalse(torch.equal(first['train'], make_random_split(labels, 13)['train']))

    def test_test_and_unlabeled_labels_do_not_change_training_or_selection(self):
        original = self.fit(self.data)
        # make a separate copy before changing labels for the leakage check
        changed = dict(self.data)
        changed['y'] = self.data['y'].clone()
        hidden_labels = torch.cat([self.data['split']['test'], self.data['split']['unlabeled']])
        changed['y'][hidden_labels] = 1 - changed['y'][hidden_labels]
        modified = self.fit(changed)
        self.assertEqual(original['history'], modified['history'])
        self.assertEqual(original['best_epoch'], modified['best_epoch'])
        np.testing.assert_array_equal(original['pred_y'], modified['pred_y'])
        for name in original['state_dict']:
            self.assertTrue(torch.equal(original['state_dict'][name], modified['state_dict'][name]))

    def test_label_budget_splits_keep_holdouts_fixed_and_training_nested(self):
        labels = np.repeat(np.arange(3), 800)
        # keep the original twenty-per-class split as the reference for larger budgets
        original = make_random_split(labels, 12)
        baseline = make_label_budget_split(labels, 12, 20)
        for name in original:
            self.assertTrue(torch.equal(original[name], baseline[name]))
        previous = set(baseline['train'].tolist())
        for budget in (40, 60):
            # add training labels while checking that validation and test papers stay fixed
            expanded = make_label_budget_split(labels, 12, budget)
            for name in ('validation', 'test'):
                self.assertTrue(torch.equal(baseline[name], expanded[name]))
            training = set(expanded['train'].tolist())
            self.assertTrue(previous.issubset(training))
            np.testing.assert_array_equal(np.bincount(labels[expanded['train'].numpy()]), [budget] * 3)
            # combine the sets to check that every paper appears once, with no overlap
            combined = np.concatenate([indices.numpy() for indices in expanded.values()])
            np.testing.assert_array_equal(np.sort(combined), np.arange(len(labels)))
            again = make_label_budget_split(labels, 12, budget)
            self.assertTrue(torch.equal(again['train'], expanded['train']))
            previous = training

    def test_aggregation_separates_label_budgets_and_limits_paper_comparison(self):
        rows = [{'dataset': 'cora', 'train_per_class': budget, 'split_seed': 0,
                 'model_seed': 0, 'metrics': {'accuracy': value}}
                for budget, value in [(20, 0.7), (40, 0.8)]]
        result = aggregate_runs(rows)
        self.assertEqual(result['cora_labels_20']['metrics']['accuracy']['mean'], 0.7)
        self.assertEqual(result['cora_labels_40']['metrics']['accuracy']['mean'], 0.8)
        self.assertEqual(result['cora_labels_20']['paper_random_split_accuracy_percent'], 80.1)
        self.assertIsNone(result['cora_labels_40']['accuracy_gap_percentage_points'])

    # validation labels do not change optimizer updates
    def test_validation_labels_do_not_change_optimizer_updates(self):
        original = self.fit(self.data)
        changed = dict(self.data)
        changed['y'] = self.data['y'].clone()
        changed['y'][self.data['split']['validation']] = 1 - changed['y'][self.data['split']['validation']]
        modified = self.fit(changed)
        self.assertEqual([row['optimization_loss'] for row in original['history']],
                         [row['optimization_loss'] for row in modified['history']])

    def test_patience_stops_on_a_plateau_and_restores_first_best_epoch(self):
        data = dict(self.data)
        data['X'] = torch.zeros_like(data['X'])
        model = Method_GCN(3, 2, max_epoch=20, patience=2, model_seed=17, log_every=100)
        model.data = data
        with contextlib.redirect_stdout(io.StringIO()):
            learned = model.run()
        self.assertEqual(learned['best_epoch'], 1)
        self.assertEqual(learned['epochs_completed'], 3)
        self.assertEqual(learned['stopping_reason'], 'patience exhausted')

    # artifacts reproduce selected checkpoint and refuse overwrite
    def test_artifacts_reproduce_selected_checkpoint_and_refuse_overwrite(self):
        learned = self.fit(self.data)
        evaluator = Evaluate_Classification(2)
        evaluator.data = learned
        learned['metrics'] = evaluator.evaluate()
        output = self.folder / 'results'
        # save this short run so the test can reload its checkpoint and metadata
        saver = Result_Saver(output)
        saver.data = learned
        with contextlib.redirect_stdout(io.StringIO()):
            saver.save()
        summary = json.loads((output / 'summary.json').read_text())
        best = min(learned['history'], key=lambda row: row['validation_loss'])
        self.assertEqual(summary['best_epoch'], best['epoch'])
        self.assertAlmostEqual(summary['best_validation_loss'], best['validation_loss'])
        self.assertIsNotNone(summary['runtime']['torch'])
        checkpoint = torch.load(output / 'best_model.pt', weights_only=True)
        model = Method_GCN(3, 2)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        with torch.no_grad():
            logits = model(self.data['X'], self.data['A_hat'])
        np.testing.assert_array_equal(logits[self.data['split']['test']].argmax(1).numpy(), learned['pred_y'])
        with self.assertRaises(FileExistsError):
            saver.save()

    # aggregation reports standard error and no error for one run
    def test_aggregation_reports_standard_error_and_no_error_for_one_run(self):
        row = {'dataset': 'cora', 'split_seed': 0, 'model_seed': 0, 'metrics': {'accuracy': 0.7}}
        self.assertIsNone(aggregate_runs([row])['cora']['metrics']['accuracy']['standard_error'])
        other = copy.deepcopy(row)
        other['metrics']['accuracy'] = 0.9
        other['split_seed'], other['model_seed'] = 1, 1
        accuracy = aggregate_runs([row, other])['cora']['metrics']['accuracy']
        self.assertAlmostEqual(accuracy['mean'], 0.8)
        self.assertAlmostEqual(accuracy['standard_error'], 0.1)

    def test_paper_reference_is_not_attached_to_architecture_or_graph_ablations(self):
        row = {'dataset': 'cora', 'split_seed': 0, 'model_seed': 0, 'train_per_class': 20,
               'metrics': {'accuracy': .7}, 'hidden_sizes': [16], 'graph_mode': 'citations'}
        self.assertEqual(aggregate_runs([row])['cora']['paper_random_split_accuracy_percent'], 80.1)
        for changes in ({'hidden_sizes': []}, {'hidden_sizes': [32]}, {'graph_mode': 'self-only'}):
            modified = dict(row, **changes)
            result = aggregate_runs([modified])['cora']
            self.assertIsNone(result['paper_random_split_accuracy_percent'])
            self.assertIsNone(result['accuracy_gap_percentage_points'])


if __name__ == '__main__':
    unittest.main()
