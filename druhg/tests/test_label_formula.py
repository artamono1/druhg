"""Labeling formula, checked against Clusterizer before any edit.

``side`` is the formula in ``Group.aggregate`` / the pair seed in
``Clusterizer.emerge_still`` today:

* a new pair stores ``1 / v``
* a clusterizing side contributes its own point count to ``same_parent_points``
* that count is only a gate: any clustering adds a flat ``1 / v``

``connection`` is the agreed replacement, not yet in the library:

* a new pair stores ``(2 - 1) / (2 v) = 1 / (2 v)``
* if either side clusterizes, ``N`` is the whole connection ``N1 + N2``
* the added reciprocal is ``(N - 1) / (N v)``

Clusterizer is asserted against ``side`` only. ``connection`` is asserted
against the hand values below, so those numbers can be checked before the edit.
"""
import numpy as np

from druhg._druhg_group import (
    allocate_buffer_clusters, allocate_buffer_sizes, debug_aggregate_heights,
)
from druhg._druhg_label import Clusterizer

_PRECISION = 1e-7


class _Node(object):
    def __init__(self, sum_reciprocals):
        self.sum_reciprocals = sum_reciprocals


def _will_cluster(size, edges, node, border, osize, oedges):
    # Group.will_cluster. ``edges`` is this side's link count before the decision.
    assert edges > 0 and (oedges > 0 or (oedges == 0 and osize == 1))
    if border <= 0:
        return edges
    new_form = border * osize * node.sum_reciprocals * edges
    old_shells = 1. * (edges + oedges) * size
    if new_form + _PRECISION >= old_shells:
        return -edges
    return edges


def _aggregate(size, edges, node, v, osize, oedges, onode, formula):
    # Group.aggregate. Negative ``edges`` means that side clusterized.
    res = (0 if edges < 0 else edges) \
        + (0 if oedges < 0 else oedges) \
        + (1 if (edges < 0 or oedges < 0) else 0)

    if formula == 'side':
        same_parent_points = size * (edges < 0) + osize * (oedges < 0)
        added = (1. / v) if same_parent_points else 0.
    elif formula == 'connection':
        same_parent_points = (size + osize) if (edges < 0 or oedges < 0) else 0
        added = ((same_parent_points - 1.) / (v * same_parent_points)
                 if same_parent_points else 0.)
    else:
        raise ValueError(formula)

    node.sum_reciprocals = (0. if edges < 0 else node.sum_reciprocals) \
        + (0. if oedges < 0 else onode.sum_reciprocals) \
        + added
    return res


def _pair_seed(v, formula):
    if v == 0:
        return 0.
    if formula == 'side':
        return 1. / v
    if formula == 'connection':
        return 1. / (2. * v)
    raise ValueError(formula)


def emerge_reference(parent, values, formula):
    """Python reading of ``Clusterizer.emerge_still`` plus one formula.

    ``sums[k]`` is the reciprocal written when internal node ``k`` was formed.
    The next merge reads that value. A later merge reuses the node object as
    its accumulator; the snapshot here keeps the value the next merge saw.
    """
    parent = np.asarray(parent, dtype=np.intp)
    values = np.asarray(values, dtype=np.float64)
    n = parent.shape[0] // 2
    offset = n + 1
    clusters = np.zeros(n - 1, dtype=np.intp)
    sizes = np.zeros(n - 1, dtype=np.intp)
    sums = np.full(n - 1, np.nan, dtype=np.float64)
    nodes = {}

    for u in range(n):
        p = parent[u]
        if p == 0:
            continue
        p -= offset
        y_size = sizes[p]
        sizes[p] = y_size + 1
        if y_size != 0:
            clusters[p] = 1
            nodes[p] = _Node(_pair_seed(values[p], formula))
            sums[p] = nodes[p].sum_reciprocals

    for u in range(n + 1, 2 * n):
        i = u - offset
        p = parent[u]
        if p == 0:
            if sizes[i] == 0:
                break
            continue
        p -= offset
        x_size = sizes[i]
        y_size = sizes[p]
        sizes[p] = y_size + x_size
        if y_size == 0:
            clusters[p] = i
            continue

        v = values[p]
        x_node = nodes[i]
        x_edges = int(clusters[i])
        y_edges_before = 0
        y_edges = -1
        y_node = _Node(0.)
        if y_size != 1:
            j = int(clusters[p])
            y_node = nodes[j]
            y_edges_before = int(clusters[j])
            y_edges = _will_cluster(
                y_size, y_edges_before, y_node, v, x_size, x_edges)
            clusters[j] = y_edges

        x_edges = _will_cluster(
            x_size, x_edges, x_node, v, y_size, y_edges_before)
        clusters[i] = x_edges
        clusters[p] = _aggregate(
            x_size, x_edges, x_node, v, y_size, y_edges, y_node, formula)
        nodes[p] = x_node
        sums[p] = x_node.sum_reciprocals

    labels = _mark_labels(parent, clusters, sizes, limit_l=1, limit_h=n)
    return clusters, sizes, sums, labels


def _mark_labels(parent, clusters, sizes, limit_l, limit_h):
    # Clusterizer._mark_labels. The highest clusterizing ancestor wins.
    n = parent.shape[0] // 2
    offset = n + 1
    labels = np.empty(n, dtype=np.intp)
    for i in range(n - 1, -1, -1):
        p = parent[i]
        label = -1
        while p != 0:
            pp = p - offset
            if sizes[pp] > limit_h:
                break
            if clusters[pp] < 0 and sizes[pp] >= limit_l:
                label = pp
            p = parent[p]
        labels[i] = label
    return labels


def _run_clusterizer(parent, values):
    parent = np.asarray(parent, dtype=np.intp)
    values = np.asarray(values, dtype=np.float64)
    n = parent.shape[0] // 2
    clusters = allocate_buffer_clusters(n)
    sizes = allocate_buffer_sizes(n)
    groups = np.zeros(n - 1, dtype=np.intp)
    clusterizer = Clusterizer(
        parent, n, values, None, clusters, sizes, groups)
    clusterizer.emerge(precision=_PRECISION, run_motion=False)
    labels = np.empty(n, dtype=np.intp)
    clusterizer.label(labels, size_range=[1, n])
    return np.array(clusters, copy=True), np.array(sizes, copy=True), labels


def _pair(distance):
    # Points 0, 1. Internal node 0, union-find label 3.
    parent = np.zeros(4, dtype=np.intp)
    parent[0] = parent[1] = 3
    return parent, np.array([distance], dtype=np.float64)


def _two_pairs(va, vb, vm):
    # (0, 1) node 0, (2, 3) node 1, merge node 2.
    parent = np.zeros(8, dtype=np.intp)
    parent[0] = parent[1] = 5
    parent[2] = parent[3] = 6
    parent[5] = parent[6] = 7
    return parent, np.array([va, vb, vm], dtype=np.float64)


def _two_pairs_plus_point(va, vb, v_ab, v_top):
    # (0, 1) node 0, (2, 3) node 1, merge node 2, point 4 joins as node 3.
    parent = np.zeros(10, dtype=np.intp)
    parent[0] = parent[1] = 6
    parent[2] = parent[3] = 7
    parent[4] = 9
    parent[6] = parent[7] = 8
    parent[8] = 9
    return parent, np.array([va, vb, v_ab, v_top], dtype=np.float64)


def _expect(clusters, sizes, sums, labels):
    return {
        'clusters': np.array(clusters, dtype=np.intp),
        'sizes': np.array(sizes, dtype=np.intp),
        'sums': np.array(sums, dtype=np.float64),
        'labels': np.array(labels, dtype=np.intp),
    }


# Hand values for both formulas. ``sums`` is what the next merge reads.
_CASES = [
    dict(
        name='one pair',
        tree=_pair(4.),
        # No merge above the pair, so it is not a cluster either way.
        # Saved reciprocal is 1/4 today, 1/8 under the connection rule.
        side=_expect([1], [2], [0.25], [-1, -1]),
        connection=_expect([1], [2], [0.125], [-1, -1]),
    ),
    dict(
        name='two equal pairs, short bridge',
        tree=_two_pairs(1., 1., 1.),
        # new_form = v * 2 * sum * 1, old_shells = 4.
        # side sum=1 → 2 < 4; connection sum=1/2 → 1 < 4. Neither side clusterizes.
        side=_expect([1, 1, 2], [2, 2, 4], [1., 1., 2.], [-1, -1, -1, -1]),
        connection=_expect(
            [1, 1, 2], [2, 2, 4], [0.5, 0.5, 1.], [-1, -1, -1, -1]),
    ),
    dict(
        name='two equal pairs, both clusterize',
        tree=_two_pairs(1., 1., 4.),
        # side: 4*2*1 = 8 >= 4. connection: 4*2*(1/2) = 4 >= 4.
        # Parent sum: side adds 1/v = 1/4. connection adds 3/(4*4) = 3/16.
        # Flat labels stay on the two pairs; the parent count stays positive.
        side=_expect(
            [-1, -1, 1], [2, 2, 4], [1., 1., 0.25], [0, 0, 1, 1]),
        connection=_expect(
            [-1, -1, 1], [2, 2, 4], [0.5, 0.5, 0.1875], [0, 0, 1, 1]),
    ),
    dict(
        name='tight pair and loose pair, bridge 3',
        tree=_two_pairs(1., 10., 3.),
        # side sum of the tight pair is 1, so 3*2*1 = 6 >= 4 and it clusterizes.
        # connection sum is 1/2, so 3*2*(1/2) = 3 < 4 and it does not.
        # This is the pair-seed part of the change.
        side=_expect(
            [-1, 1, 2], [2, 2, 4], [1., 0.1, 0.1 + 1. / 3.], [0, 0, -1, -1]),
        connection=_expect(
            [1, 1, 2], [2, 2, 4], [0.5, 0.05, 0.55], [-1, -1, -1, -1]),
    ),
    dict(
        name='tight pair and loose pair, bridge 5',
        tree=_two_pairs(1., 10., 5.),
        # Both formulas clusterize the tight pair only.
        # side saves 1/10 + 1/5 = 0.3 (flat 1/v, N was the tight side's 2).
        # connection saves 1/20 + 3/(4*5) = 0.2 (N = 4, the whole bridge).
        # Labels still agree; the next merge is what diverges.
        side=_expect(
            [-1, 1, 2], [2, 2, 4], [1., 0.1, 0.3], [0, 0, -1, -1]),
        connection=_expect(
            [-1, 1, 2], [2, 2, 4], [0.5, 0.05, 0.2], [0, 0, -1, -1]),
    ),
    dict(
        name='bridge then a point at 12',
        tree=_two_pairs_plus_point(1., 10., 5., 12.),
        # Group of 4 has 2 links. It clusterizes into the point when
        # v_top * sum >= 4. side sum 0.3 → 3.6 < 4. connection sum 0.2 → 2.4 < 4.
        side=_expect(
            [-1, 1, 2, 3], [2, 2, 4, 5],
            [1., 0.1, 0.3, 0.3 + 1. / 12.],
            [0, 0, -1, -1, -1]),
        connection=_expect(
            [-1, 1, 2, 3], [2, 2, 4, 5],
            [0.5, 0.05, 0.2, 0.2 + 4. / 60.],
            [0, 0, -1, -1, -1]),
    ),
    dict(
        name='bridge then a point at 16',
        tree=_two_pairs_plus_point(1., 10., 5., 16.),
        # side: 16 * 0.3 = 4.8 >= 4, the group of 4 clusterizes, label 2.
        # connection: 16 * 0.2 = 3.2 < 4, only the tight pair stays a cluster.
        side=_expect(
            [-1, 1, -2, 1], [2, 2, 4, 5],
            [1., 0.1, 0.3, 1. / 16.],
            [2, 2, 2, 2, -1]),
        connection=_expect(
            [-1, 1, 2, 3], [2, 2, 4, 5],
            [0.5, 0.05, 0.2, 0.25],
            [0, 0, -1, -1, -1]),
    ),
    dict(
        name='bridge then a point at 24',
        tree=_two_pairs_plus_point(1., 10., 5., 24.),
        # side: 24 * 0.3 = 7.2 >= 4. connection: 24 * 0.2 = 4.8 >= 4.
        # Both label the group of 4. The saved top reciprocal still differs:
        # side adds 1/24, connection adds 4/(5*24) = 1/30.
        side=_expect(
            [-1, 1, -2, 1], [2, 2, 4, 5],
            [1., 0.1, 0.3, 1. / 24.],
            [2, 2, 2, 2, -1]),
        connection=_expect(
            [-1, 1, -2, 1], [2, 2, 4, 5],
            [0.5, 0.05, 0.2, 1. / 30.],
            [2, 2, 2, 2, -1]),
    ),
]


def _assert_emerge(parent, values, formula, expected):
    clusters, sizes, sums, labels = emerge_reference(parent, values, formula)
    np.testing.assert_array_equal(clusters, expected['clusters'])
    np.testing.assert_array_equal(sizes, expected['sizes'])
    np.testing.assert_allclose(sums, expected['sums'], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(labels, expected['labels'])


def test_side_formula_matches_clusterizer():
    for case in _CASES:
        parent, values = case['tree']
        clusters, sizes, sums, labels = emerge_reference(parent, values, 'side')
        got_c, got_s, got_l = _run_clusterizer(parent, values)
        np.testing.assert_array_equal(
            got_c, clusters, err_msg=case['name'])
        np.testing.assert_array_equal(
            got_s, sizes, err_msg=case['name'])
        np.testing.assert_array_equal(
            got_l, labels, err_msg=case['name'])
        _assert_emerge(parent, values, 'side', case['side'])
        # The library does not expose the reciprocal. These sums are what
        # produced the cluster flags Clusterizer just matched.
        assert np.all(np.isfinite(sums))


def test_connection_formula_is_specified():
    """Hand values for the edit. Clusterizer is still on the side formula."""
    disagreed = []
    for case in _CASES:
        parent, values = case['tree']
        _assert_emerge(parent, values, 'connection', case['connection'])
        _, _, side_labels = _run_clusterizer(parent, values)
        if not np.array_equal(side_labels, case['connection']['labels']):
            disagreed.append(case['name'])
    assert 'tight pair and loose pair, bridge 3' in disagreed
    assert 'bridge then a point at 16' in disagreed


def test_path_height_recurrence():
    """area_height is the leaf-to-node path sum. cluster_height rebases a side
    that joins and keeps the stored sum of a side that does not.
    """
    # Two pairs, neither side joins. Four points at depth 2 sum to 8.
    # Each pair keeps its own path sum of 2.
    area, cluster = debug_aggregate_heights(2, 1, 2, 2, 2, 1, 2, 2)
    assert (area, cluster) == (8, 4)

    # Both sides join. The cluster sum is the same path sum, rebased.
    area, cluster = debug_aggregate_heights(2, -1, 2, 2, 2, -1, 2, 2)
    assert (area, cluster) == (8, 8)
    assert area >= cluster

    # A chain that absorbs every new point. A point is the zero stub.
    # area(k) = k(k+1)/2 - 1.
    area, cluster, size = 2, 2, 2
    for k in range(3, 8):
        area, cluster = debug_aggregate_heights(
            size, -1, area, cluster, 1, -1, 0, 0)
        size += 1
        expect = k * (k + 1) // 2 - 1
        assert (area, cluster) == (expect, expect)
        assert area >= cluster
