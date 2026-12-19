import networkx as nx
import numpy as np
import pytest

import elpigraph
from elpigraph._graph_editing import _cycle_nodes, find_all_cycles, flatten
from elpigraph.src.core import ComputeSpringLaplacianMatrix, Encode2ElasticMatrix


def lattice(n):
    pos = np.array([[j, i] for i in range(n) for j in range(n)], float)
    edges = np.array(
        [(i * n + j, (i + 1) * n + j) for i in range(n - 1) for j in range(n)]
        + [(i * n + j, i * n + j + 1) for i in range(n) for j in range(n - 1)]
    )
    return pos, edges


def test_cycle_nodes_matches_enumerated_cycles():
    rng = np.random.default_rng(0)
    for _ in range(200):
        k = int(rng.integers(3, 12))
        # random multigraph-like edge lists, with self-loops and parallel edges
        edges = rng.integers(k, size=(int(rng.integers(k - 1, 2 * k)), 2))
        cycles = find_all_cycles(nx.Graph(edges.tolist()))
        expected = sorted(set(flatten(cycles))) if cycles else []
        assert _cycle_nodes(edges) == expected


def test_cycle_nodes_tree_and_tail():
    assert _cycle_nodes(np.array([[0, 1], [1, 2], [1, 3], [3, 4]])) == []
    _, edges = lattice(3)
    edges = np.vstack([edges, [[8, 9], [9, 10]]])
    assert _cycle_nodes(edges) == list(range(9))


@pytest.mark.parametrize("n", [5, 20])
def test_refitGraph_many_cycles(n):
    # 5x5 has 9,349 simple cycles and raised RecursionError (issue #20)
    pos, edges = lattice(n)
    X = pos[np.random.default_rng(0).integers(len(pos), size=2000)]
    PG = {"NodePositions": pos.copy(), "Edges": [edges], "Lambda": 0.01, "Mu": 0.1}
    elpigraph.refitGraph(X, PG)
    assert PG["NodePositions"].shape == pos.shape
    assert np.isfinite(PG["NodePositions"]).all()


def _spring_laplacian_reference(EM):
    # straightforward dense version of the star-spring Laplacian
    Mu = np.diag(EM).copy()
    Lam = EM - np.diag(Mu)
    S = np.diag(Lam.sum(axis=0)) - Lam
    for c in np.nonzero(Mu > 0)[0]:
        leaves = np.nonzero(Lam[c] > 0)[0]
        K = len(leaves)
        S[c, c] += Mu[c]
        S[c, leaves] -= Mu[c] / K
        S[leaves, c] -= Mu[c] / K
        S[np.ix_(leaves, leaves)] += Mu[c] / K ** 2
    return S


def test_spring_laplacian_matches_reference():
    rng = np.random.default_rng(1)
    for seed in range(50):
        G = nx.gnm_random_graph(15, 25, seed=seed)
        edges = np.array(G.edges())
        n = edges.max() + 1
        EM = Encode2ElasticMatrix(edges, rng.random(len(edges)), rng.random(n))
        np.testing.assert_allclose(
            ComputeSpringLaplacianMatrix(EM), _spring_laplacian_reference(EM), atol=1e-12
        )


@pytest.fixture
def tree_data():
    import os
    return np.genfromtxt(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "tree_data.csv"),
        delimiter=",",
    )


def test_tree_mode2_and_verbose(tree_data):
    # energy without PointWeights used to fail to compile (Mode=2, verbose=True)
    for kw in ({"Mode": 2}, {"verbose": True}):
        pg = elpigraph.computeElasticPrincipalTree(tree_data, NumNodes=10, **kw)[0]
        assert pg["NodePositions"].shape == (10, tree_data.shape[1])


def test_tree_n_cores_matches_serial(tree_data):
    # the parallel branch used to raise UnboundLocalError; MinParOp=1 makes
    # it run from the first grammar steps
    serial = elpigraph.computeElasticPrincipalTree(tree_data, NumNodes=10, n_cores=1, MinParOp=1)[0]
    parallel = elpigraph.computeElasticPrincipalTree(tree_data, NumNodes=10, n_cores=2, MinParOp=1)[0]
    np.testing.assert_allclose(parallel["NodePositions"], serial["NodePositions"])
    np.testing.assert_array_equal(parallel["Edges"][0], serial["Edges"][0])
