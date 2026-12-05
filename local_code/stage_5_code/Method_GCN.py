"""gcn written with pytorch matrix operations"""

import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from local_code.base_class.method import method


def seed_everything(seed):
    """repeat weight initialization and dropout draws for a given model seed"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class GraphConvolution(nn.Module):
    """transform features, then aggregate using the normalized adjacency"""

    def __init__(self, input_size, output_size):
        super().__init__()
        # xavier initialization gives the weights a useful starting scale
        self.weight = nn.Parameter(torch.empty(input_size, output_size))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adjacency):
        # x @ w learns new features, and a_hat mixes them with connected papers' features
        return torch.sparse.mm(adjacency, features @ self.weight)


class GCN(nn.Module):
    """stack graph-convolution layers using the requested hidden widths"""

    def __init__(self, input_size, num_classes, hidden_sizes=(16,), dropout=0.5):
        super().__init__()
        dimensions = [input_size, *hidden_sizes, num_classes]
        # [f, 16, c] gives two layers; [f, c] gives one with no hidden layer
        self.layers = nn.ModuleList([
            GraphConvolution(left, right)
            for left, right in zip(dimensions[:-1], dimensions[1:])
        ])
        self.dropout = dropout

    def forward(self, features, adjacency):
        hidden = features
        # every layer processes all papers together, only hidden layers use relu
        for index, layer in enumerate(self.layers):
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            hidden = layer(hidden, adjacency)
            if index < len(self.layers) - 1:
                hidden = F.relu(hidden)
        # return raw class scores; cross entropy handles their normalization
        return hidden


class Method_GCN(method, nn.Module):
    """train the network, select weights using validation loss, then predict test topics"""

    def __init__(self, input_size, num_classes, hidden_sizes=(16,), dropout=0.5,
                 learning_rate=0.01, l2=5e-4, max_epoch=200, patience=10,
                 model_seed=0, log_every=10):
        method.__init__(self, 'Stage 5 GCN', 'Full-graph semi-supervised node classification')
        nn.Module.__init__(self)
        self.config = {
            'input_size': input_size, 'num_classes': num_classes,
            'hidden_sizes': list(hidden_sizes), 'graph_convolution_layers': len(hidden_sizes) + 1,
            'dropout': dropout, 'learning_rate': learning_rate, 'l2': l2,
            # save the stopping settings and the seed along with the optimizer settings
            'max_epoch': max_epoch, 'patience': patience, 'model_seed': model_seed,
            'optimizer': 'Adam', 'initialization': 'Xavier uniform',
            'bias': False, 'l2_scope': 'first layer only: 0.5 * l2 * sum(W0**2)',
            'checkpoint_selection': 'minimum validation cross entropy',
            'early_stopping': 'consecutive epochs without a new minimum validation cross entropy',
        }
        seed_everything(model_seed)
        self.network = GCN(input_size, num_classes, hidden_sizes, dropout)
        self.log_every = log_every

    def forward(self, features, adjacency):
        return self.network(features, adjacency)

    def first_layer_l2(self):
        # penalize large first-layer weights, using half the sum of squares to match the original gcn
        return 0.5 * self.config['l2'] * self.network.layers[0].weight.square().sum()

    def run(self):
        # reset dropout's random sequence for each repeatable run
        seed_everything(self.config['model_seed'])
        started = time.perf_counter()
        features = self.data['X']
        adjacency = self.data['A_hat']
        labels = self.data['y']
        split = self.data['split']
        training, validation = split['train'], split['validation']
        # l2 is added explicitly below, so adam has no optimizer-wide weight decay
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config['learning_rate'])
        best_loss = float('inf')
        best_epoch, stale_epochs = 0, 0
        best_weights = None
        history = []
        stopped_early = False

        # repeat the full-graph training update until the epoch limit or early stopping
        for epoch in range(1, self.config['max_epoch'] + 1):
            # one epoch is one full-graph forward pass and one weight update
            self.train()
            optimizer.zero_grad(set_to_none=True)
            logits = self(features, adjacency)
            # only training labels influence gradients, all nodes still pass messages
            optimization_loss = F.cross_entropy(logits[training], labels[training]) + self.first_layer_l2()
            optimization_loss.backward()
            optimizer.step()

            # evaluate both curves on the updated weights with dropout disabled
            self.eval()
            with torch.no_grad():
                logits = self(features, adjacency)
                train_loss = F.cross_entropy(logits[training], labels[training]).item()
                validation_loss = F.cross_entropy(logits[validation], labels[validation]).item()
                train_accuracy = (logits[training].argmax(1) == labels[training]).float().mean().item()
                # count how many held-out validation papers have the right predicted topic
                validation_accuracy = (logits[validation].argmax(1) == labels[validation]).float().mean().item()
            history.append({
                'epoch': epoch, 'train_loss': train_loss, 'validation_loss': validation_loss,
                'train_accuracy': train_accuracy, 'validation_accuracy': validation_accuracy,
                # also save the actual training objective, which includes dropout and the l2 penalty
                'optimization_loss': optimization_loss.item(),
            })
            if validation_loss < best_loss:
                best_loss, best_epoch, stale_epochs = validation_loss, epoch, 0
                # clone tensors: keeping references would let later updates change them
                best_weights = {name: value.detach().cpu().clone() for name, value in self.state_dict().items()}
            else:
                stale_epochs += 1
            if epoch == 1 or epoch % self.log_every == 0:
                print(f'Epoch {epoch:3d}: train CE={train_loss:.4f}, val CE={validation_loss:.4f}, '
                      f'train acc={train_accuracy:.3f}, val acc={validation_accuracy:.3f}')
            # track how long it has been since validation loss last improved
            if self.config['patience'] and stale_epochs >= self.config['patience']:
                stopped_early = True
                break

        # test the checkpoint selected by validation, rather than the final epoch
        self.load_state_dict(best_weights)
        self.eval()
        with torch.no_grad():
            logits = self(features, adjacency)
            test = split['test']
            test_loss = F.cross_entropy(logits[test], labels[test]).item()
            predictions = logits[test].argmax(1).cpu().numpy()
        elapsed = time.perf_counter() - started
        print(f'Restored epoch {best_epoch}; completed {len(history)} epochs in {elapsed:.2f}s')
        # return predictions and run details for evaluation/saving
        return {
            'config': dict(self.config), 'dataset_stats': self.data['stats'],
            'class_names': self.data['class_names'], 'node_ids': self.data['node_ids'],
            'split': {name: indices.cpu().numpy() for name, indices in self.data['split'].items()},
            'history': history, 'best_epoch': best_epoch, 'epochs_completed': len(history),
            'best_validation_loss': best_loss, 'test_loss': test_loss,
            # record why training ended and keep the final test predictions with the chosen weights
            'stopping_reason': 'patience exhausted' if stopped_early else 'maximum epochs',
            'elapsed_seconds': elapsed,
            'true_y': self.data['y'][self.data['split']['test']].numpy(), 'pred_y': predictions,
            'state_dict': best_weights,
        }
