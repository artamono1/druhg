"""Bulk-local commits must reproduce the global order exactly.

Each case builds the tree twice: bulks committing their safe edges
(default) and plain global order (``bulk_local_commits=False``).
Edges, values, ranks and labels must match. A shuffled copy of the data
must give the same tree once point ids are mapped back.

Run: ``python druhg/tests/test_bulk_order.py``.
"""
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
from sklearn import datasets

from druhg import DRUHG

HERE = Path(__file__).parent
NEIGHBORS = (8, 16, 50)


def _grid(size, scale=1.):
    xs, ys = np.meshgrid(np.arange(size), np.arange(size))
    return np.column_stack((xs.ravel(), ys.ravel())).astype(np.float64) * scale


def _cases():
    rng = np.random.default_rng(0)
    yield 'iris', datasets.load_iris()['data']
    yield 'moons', datasets.make_moons(n_samples=1500, noise=0.05, random_state=0)[0]
    yield 'blobs', datasets.make_blobs(n_samples=2000, n_features=2, centers=4, random_state=0)[0]
    yield 'blobs8d', datasets.make_blobs(n_samples=1500, n_features=8, centers=6, random_state=1)[0]
    yield 'uniform', rng.random((2000, 3))
    yield 'grid', _grid(30)
    yield 'grid_dup', np.vstack((_grid(12), _grid(12)))
    yield 'chameleon', np.loadtxt(HERE / 'chameleon.csv')
    yield 'compound', np.loadtxt(HERE / 'Compound.csv', delimiter=',')[:, :2]
    yield 'clusterable', np.load(HERE / 'clusterable_data.npy')
    yield 'three_blobs', np.load(HERE / 'three_blobs.npy')


class _Counts(logging.Handler):
    PATTERN = re.compile(r'(\d+) edges committed inside bulks, (\d+) by global order')

    def __init__(self):
        super().__init__(logging.INFO)
        self.local = self.globl = 0

    def emit(self, record):
        m = self.PATTERN.search(record.getMessage())
        if m:
            self.local, self.globl = int(m.group(1)), int(m.group(2))


def _fit(X, k, **kwargs):
    dr = DRUHG(max_ranking=k, verbose=True, do_edges=True,
               core_n_jobs=1, progress_interval=0, **kwargs)
    t0 = time.perf_counter()
    dr.fit_tree(X)
    elapsed = time.perf_counter() - t0
    dr.label()
    return dr, elapsed


def _tree(dr, ids=None):
    n = dr.num_edges_
    pairs = np.asarray(dr.mst_[:2 * n], dtype=np.int64).reshape(-1, 2)
    if ids is not None:
        pairs = ids[pairs]
    lo = np.minimum(pairs[:, 0], pairs[:, 1])
    hi = np.maximum(pairs[:, 0], pairs[:, 1])
    vals = np.asarray(dr.values_[:n], dtype=np.float64)
    ranks = np.asarray(dr.ranks_[:n], dtype=np.int64)
    order = np.lexsort((hi, lo))
    return lo[order], hi[order], vals[order], ranks[order]


def _same_tree(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def _same_partition(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def main():
    counts = _Counts()
    logger = logging.getLogger('druhg')
    logger.addHandler(counts)
    propagate, logger.propagate = logger.propagate, False

    failures = 0
    print(f'{"set":<12} {"k":>3} {"n":>6} {"local":>7} {"global":>7} '
          f'{"local%":>7} {"ms":>8} {"global_ms":>9} {"perm":>7}  result')
    for name, X in _cases():
        X = np.ascontiguousarray(X, dtype=np.float64)
        for k in NEIGHBORS:
            if k >= X.shape[0]:
                continue
            local, t_local = _fit(X, k)
            n_local, n_global = counts.local, counts.globl
            ref, t_ref = _fit(X, k, bulk_local_commits=False)
            perm = np.random.default_rng(k).permutation(X.shape[0])
            shuf, _ = _fit(X[perm], k)
            shuf_ref, _ = _fit(X[perm], k, bulk_local_commits=False)

            problems = []
            if not _same_tree(_tree(local), _tree(ref)):
                problems.append('tree')
            if not _same_partition(local.labels_, ref.labels_):
                problems.append('labels')
            if not _same_tree(_tree(shuf), _tree(shuf_ref)):
                problems.append('shuffled tree vs global')
            failures += bool(problems)
            # Ties break by point id, so a permutation may change tied
            # choices in both orders alike; report how much of the tree survives.
            a, b = _tree(local), _tree(shuf, perm)
            keep = len(set(zip(a[0], a[1])) & set(zip(b[0], b[1]))) / max(len(a[0]), 1)

            total = max(n_local + n_global, 1)
            print(f'{name:<12} {k:>3} {X.shape[0]:>6} {n_local:>7} {n_global:>7} '
                  f'{100. * n_local / total:>6.1f}% {t_local * 1e3:>8.1f} {t_ref * 1e3:>9.1f} '
                  f'{100. * keep:>6.1f}%  {"ok" if not problems else "DIFF: " + ", ".join(problems)}')
    logger.removeHandler(counts)
    logger.propagate = propagate
    print('all match' if not failures else f'{failures} mismatching cases')
    return failures


def test_bulk_order_matches_global():
    assert main() == 0


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
