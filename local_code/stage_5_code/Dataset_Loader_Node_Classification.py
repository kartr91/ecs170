'''
Concrete IO class for a specific dataset
'''

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD

import hashlib
from pathlib import Path

from local_code.base_class.dataset import dataset
import torch
import numpy as np
import scipy.sparse as sp

class Dataset_Loader_Node_Classification(dataset):
    data = None
    dataset_name = None

    def __init__(self, seed=None, dName=None, dDescription=None):
        super().__init__(dName, dDescription)
        self.data = None

    def adj_normalize(self, mx):
        """normalize sparse matrix"""
        rowsum = np.asarray(mx.sum(1)).ravel()
        r_inv = np.zeros_like(rowsum, dtype=np.float32)
        np.power(rowsum, -0.5, out=r_inv, where=rowsum != 0)
        r_mat_inv = sp.diags(r_inv)
        return r_mat_inv @ mx @ r_mat_inv

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        return torch.sparse_coo_tensor(
            indices, values, sparse_mx.shape, check_invariants=True,
        ).coalesce()

    def encode_onehot(self, labels):
        classes = sorted(set(labels))
        classes_dict = {name: np.eye(len(classes), dtype=np.int32)[i]
                        for i, name in enumerate(classes)}
        return np.asarray([classes_dict[label] for label in labels], dtype=np.int32)

    def prepare_adjacency(self, adjacency):
        """make binary undirected connections, add self-loops, then normalize"""
        adjacency = adjacency.tocsr().astype(np.float32)
        adjacency.sum_duplicates()
        adjacency.data[:] = 1.0
        adjacency = adjacency.maximum(adjacency.T)
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()
        # count each undirected connection once before adding the self-connections
        edge_count = adjacency.nnz // 2
        adjacency = adjacency + sp.eye(adjacency.shape[0], dtype=np.float32, format='csr')
        normalized = self.adj_normalize(adjacency)
        return self.sparse_mx_to_torch_sparse_tensor(normalized), edge_count

    def load(self):
        """Load citation network dataset"""
        if self.data is not None:
            return self.data

        folder = Path(self.dataset_source_folder_path)
        node_ids, feature_rows, label_names = [], [], []
        node_hash = hashlib.sha256()
        width = None
        # each node row is: paper id, word-feature values, topic label
        # hash the original bytes so saved experiments identify their exact inputs
        with (folder / 'node').open('rb') as source:
            for line_number, raw in enumerate(source, 1):
                node_hash.update(raw)
                fields = raw.decode('utf-8').split()
                if not fields:
                    continue
                values = np.asarray(fields[1:-1], dtype=np.float32)
                if width is None:
                    width = len(values)
                node_ids.append(fields[0])
                feature_rows.append(values)
                label_names.append(fields[-1])
        # give each paper id a row number so citations can find its features
        id_to_row = {node_id: row for row, node_id in enumerate(node_ids)}

        # sorting keeps the class mapping stable across processes and hash seeds
        classes = sorted(set(label_names))
        onehot_labels = self.encode_onehot(label_names)
        labels = np.where(onehot_labels)[1].astype(np.int64)
        features = np.stack(feature_rows)
        row_sums = features.sum(axis=1, keepdims=True)
        zero_feature_nodes = int((row_sums == 0).sum())
        # normalize each paper independently, all-zero feature rows stay zero
        np.divide(features, row_sums, out=features, where=row_sums != 0)

        sources, targets = [], []
        link_hash = hashlib.sha256()
        # convert the citation file's paper ids into feature-matrix row numbers
        with (folder / 'link').open('rb') as source:
            for line_number, raw in enumerate(source, 1):
                link_hash.update(raw)
                fields = raw.decode('utf-8').split()
                if not fields:
                    continue
                sources.append(id_to_row[fields[0]])
                targets.append(id_to_row[fields[1]])
        adjacency = sp.coo_matrix(
            (np.ones(len(sources), dtype=np.float32), (sources, targets)),
            shape=(len(node_ids), len(node_ids)),
        )
        normalized, edges = self.prepare_adjacency(adjacency)
        # save metadata
        counts = np.bincount(labels, minlength=len(classes))
        stats = {
            'dataset': self.dataset_name,
            'nodes': len(node_ids),
            'features': width,
            'classes': len(classes),
            # record the graph size and the exact input files used for this run
            'undirected_edges_without_self_loops': edges,
            'input_link_rows': len(sources),
            'zero_feature_nodes': zero_feature_nodes,
            'class_counts': dict(zip(classes, counts.tolist())),
            'source_folder': str(folder.resolve()),
            'source_sha256': {'node': node_hash.hexdigest(), 'link': link_hash.hexdigest()},
            # describe the preprocessing alongside the saved dataset statistics
            'preprocessing': (
                'row-normalized features; binary undirected adjacency; one self-loop; symmetric normalization'
            ),
        }
        graph = {
            'node': id_to_row,
            'edge': np.asarray(list(zip(sources, targets)), dtype=np.int64).reshape(-1, 2),
            'X': torch.from_numpy(features), 'y': torch.from_numpy(labels),
            'utility': {
                'A': normalized,
                # keep the reverse lookup so row leads to paper id
                'reverse_idx': {row: node_id for node_id, row in id_to_row.items()},
            },
        }
        self.data = {
            'graph': graph, 'train_test_val': {},
            'node_ids': node_ids, 'class_names': classes, 'stats': stats,
        }
        print(f'{self.dataset_name}: {len(node_ids):,} nodes, {width:,} features, '
              f'{len(classes)} classes, {edges:,} undirected edges', flush=True)
        return self.data
