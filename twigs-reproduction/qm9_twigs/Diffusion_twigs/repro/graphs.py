"""Graph data contracts and exact NetworkX property evaluation."""
import hashlib
import json
from pathlib import Path
import pickle
import warnings

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

PROPERTY_FUNCTIONS = {'density': nx.density, 'clustering': nx.average_clustering,
                      'assortativity': nx.degree_assortativity_coefficient,
                      'transitivity': nx.transitivity}


def graph_properties(graph, properties, undefined='raise'):
    values = []
    for name in properties:
        if name not in PROPERTY_FUNCTIONS:
            raise ValueError(f'unsupported graph property: {name}')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            value = float(PROPERTY_FUNCTIONS[name](graph))
        if not np.isfinite(value) and undefined == 'raise':
            raise ValueError(f'undefined {name} on graph with {len(graph)} nodes')
        values.append(value)
    return values


def community_small(count=100, seed=42):
    """Seeded development generator; use GDSS's pickle for reference experiments.

    Two dense communities and sparse bridges, 12--20 nodes. Unlike the reference
    generator, internal graphs vary per draw. The saved provenance names this
    distinction so it cannot be confused with the released benchmark instances.
    """
    rng = np.random.default_rng(seed)
    graphs = []
    for _ in range(count):
        n = int(rng.integers(12, 21))
        n1 = n // 2
        graph = nx.stochastic_block_model([n1, n - n1], [[.7, .1 / n1], [.1 / n1, .7]],
                                           seed=int(rng.integers(2 ** 31)))
        components = list(nx.connected_components(graph))
        for left, right in zip(components, components[1:]):
            graph.add_edge(min(left), min(right))
        graphs.append(nx.convert_node_labels_to_integers(graph))
    return graphs


def load_graphs(path=None, dataset='community-small', seed=42):
    if path:
        path = Path(path)
        if path.suffix == '.json':
            graphs = [nx.node_link_graph(g, edges='links') for g in json.loads(path.read_text())]
        else:
            # Only load trusted reference pickle assets.
            with path.open('rb') as stream:
                graphs = pickle.load(stream)
        source = {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    elif dataset == 'enzymes':
        from torch_geometric.datasets import TUDataset
        from torch_geometric.utils import to_networkx
        data = TUDataset(str(Path(__file__).resolve().parents[2] / 'data/TU'), 'ENZYMES')
        graphs = [to_networkx(g, to_undirected=True) for g in data if g.num_nodes >= 10]
        source = {'dataset': 'TU ENZYMES', 'min_nodes': 10}
    else:
        graphs = community_small(100, seed)
        source = {'dataset': 'development-community-generator', 'seed': seed, 'count': 100}
    graphs = [nx.convert_node_labels_to_integers(nx.Graph(g)) for g in graphs]
    for graph in graphs:
        graph.remove_edges_from(nx.selfloop_edges(graph))
    return graphs, source


def tensorize(graphs, properties, feature_dim=10):
    if not graphs or any(len(g) < 2 for g in graphs):
        raise ValueError('need nonempty graphs with at least two nodes')
    max_nodes = max(map(len, graphs))
    adjacency = torch.zeros(len(graphs), max_nodes, max_nodes)
    mask = torch.zeros(len(graphs), max_nodes)
    targets = []
    for i, graph in enumerate(graphs):
        n = len(graph)
        adjacency[i, :n, :n] = torch.from_numpy(nx.to_numpy_array(graph, dtype=np.float32))
        mask[i, :n] = 1
        targets.append(graph_properties(graph, properties))
    degree = adjacency.sum(-1).long().clamp_max(feature_dim - 1)
    features = F.one_hot(degree, feature_dim).float() * mask[..., None]
    edge_mask = mask[..., None] * mask[:, None, :] * (1 - torch.eye(max_nodes))
    adjacency = (2 * adjacency - 1) * edge_mask
    return features, adjacency, torch.tensor(targets, dtype=torch.float32), mask


def decode_adjacency(adjacency, mask):
    graphs = []
    for adj, active in zip(adjacency.detach().cpu(), mask.detach().cpu()):
        n = int(active.sum())
        matrix = (adj[:n, :n] > 0).numpy().astype(np.int32)
        np.fill_diagonal(matrix, 0)
        graphs.append(nx.from_numpy_array(matrix))
    return graphs
