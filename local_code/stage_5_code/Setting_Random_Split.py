import numpy as np
import torch

from local_code.base_class.setting import setting

def make_random_split(labels, seed, train_per_class=20, validation_size=500, test_size=1000):
    """random splits, default size of 20 for training per class, 500 total validation and 1000 test"""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    training = []
    # training has an equal number of labeled examples from every topic
    for label in np.unique(labels):
        candidates = np.flatnonzero(labels == label)
        training.extend(rng.choice(candidates, train_per_class, replace=False).tolist())
    training = np.asarray(training, dtype=np.int64)
    # take validation and test papers only from the papers left after training selection
    available = np.setdiff1d(np.arange(len(labels)), training)
    available = rng.permutation(available)
    # slice one shuffled remainder so no paper appears in two sets
    return {
        'train': torch.from_numpy(rng.permutation(training)),
        'validation': torch.from_numpy(available[:validation_size].copy()),
        'test': torch.from_numpy(available[validation_size:validation_size + test_size].copy()),
        'unlabeled': torch.from_numpy(available[validation_size + test_size:].copy()),
    }


def make_label_budget_split(labels, seed, train_per_class=20):
    """expand the original 20/class split, keeping its held-out nodes fixed
    """
    labels = np.asarray(labels)
    split = make_random_split(labels, seed)
    if train_per_class == 20:
        return split
    # starts a repeatable random ordering for selecting  additional training papers
    rng = np.random.default_rng(seed)
    pool = split['unlabeled'].numpy()
    # add labels without taking any paper s away from validation/testing
    extra = []
    for label in np.unique(labels):
        candidates = pool[labels[pool] == label]
        needed = train_per_class - 20
        extra.extend(rng.permutation(candidates)[:needed].tolist())
    extra = np.asarray(extra, dtype=np.int64)
    split['train'] = torch.from_numpy(np.concatenate((split['train'].numpy(), extra)))
    split['unlabeled'] = torch.from_numpy(pool[~np.isin(pool, extra)].copy())
    return split


def apply_graph_mode(data, graph_mode='citations'):
    """remove only neighbor messages for the feature-only ablation"""
    # translate the instructor's nested io structure at the experiment boundary
    # the network continues to receive only features, labels, and propagation data
    if 'graph' in data:
        graph = data['graph']
        data = {
            'X': graph['X'], 'y': graph['y'], 'A_hat': graph['utility']['A'],
            'node_ids': data['node_ids'], 'class_names': data['class_names'],
            'stats': data['stats'],
        }
    prepared = dict(data)
    # a shallow copy lets variants share features while replacing only adjacency
    if graph_mode == 'self-only':
        nodes = data['X'].shape[0]
        indices = torch.arange(nodes, device=data['A_hat'].device)
        # identity adjacency makes a_hat @ h equal h: no information crosses papers
        prepared['A_hat'] = torch.sparse_coo_tensor(
            torch.stack((indices, indices)),
            torch.ones(nodes, dtype=data['A_hat'].dtype, device=indices.device),
            (nodes, nodes), check_invariants=True,
        ).coalesce()
    return prepared


# group the related steps together in this class
class Setting_Random_Split(setting):
    def __init__(self, split_seed=0, train_per_class=20, graph_mode='citations'):
        super().__init__(f'random split: {train_per_class} labels/class, 500 validation, 1000 test', '')
        self.split_seed = split_seed
        self.train_per_class = train_per_class
        self.graph_mode = graph_mode

    def load_run_save_evaluate(self):
        # prepare this run without changing the loader's cached graph
        data = apply_graph_mode(self.dataset.load(), self.graph_mode)
        data['split'] = make_label_budget_split(data['y'].numpy(), self.split_seed, self.train_per_class)
        data['train_test_val'] = {
            'idx_train': data['split']['train'], 'idx_val': data['split']['validation'],
            'idx_test': data['split']['test'],
        }
        # give the training method the prepared graph and the chosen paper indices
        self.method.data = data
        self.method.config['split_seed'] = self.split_seed
        self.method.config['train_per_class'] = self.train_per_class
        self.method.config['graph_mode'] = self.graph_mode
        self.method.config['split_protocol'] = (
            'original 20/class split; nested additions from its unlabeled pool; held-out sets fixed'
        )
        # train first, score held-out predictions, then save the complete result
        learned = self.method.run()
        self.evaluate.data = learned
        learned['metrics'] = self.evaluate.evaluate()
        self.result.data = learned
        self.result.save()
        return learned['metrics']
