"""Tests for interactive MST plot stats and value-graph annotations."""
import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')
from matplotlib import pyplot as plt
from matplotlib.widgets import RangeSlider

from druhg import DRUHG


@pytest.fixture(autouse=True)
def _skip_blocking_show(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)


def _blob(n=40, seed=0):
    rng = np.random.RandomState(seed)
    return np.ascontiguousarray(rng.randn(n, 2), dtype=np.float64)


def _interactive_tree(dr):
    tree = dr.single_linkage_
    tree.plot()
    return tree


def _fit(X, **kwargs):
    params = dict(limitL=1, limitH=len(X), verbose=False, do_edges=True)
    params.update(kwargs)
    dr = DRUHG(**params)
    dr.fit(X)
    return dr


def test_mst_stats_are_recorded():
    X = _blob()
    dr = _fit(X)

    assert dr.num_edges_ == 39
    assert dr.mst_time_ is not None and dr.mst_time_ >= 0.
    assert 0 < dr.num_pure_edges_ <= dr.num_edges_
    assert dr.num_bulks_ is not None and dr.num_bulks_ >= 1
    assert dr.num_pure_edges_ + dr.num_bulks_ == len(X)


def test_interactive_plot_has_value_graph_without_values_slider():
    X = _blob()
    dr = _fit(X)

    plt.close('all')
    tree = _interactive_tree(dr)
    try:
        assert tree.qty_slider is not None
        assert isinstance(tree.qty_slider, RangeSlider)
        assert not hasattr(tree, 'dis_slider') or tree.dis_slider is None
        slider_axes = [ax for ax in tree.fig.axes if ax is tree.qty_slider.ax]
        assert slider_axes == [tree.axs[0, 1]]

        axvals = tree.axs[1, 0]
        assert axvals.lines
        texts = [t.get_text() for t in axvals.texts]
        pct = 100. * dr.num_pure_edges_ / (len(X) - 1)
        assert any('Pure' in text and str(dr.num_pure_edges_) in text and '%.1f%%' % pct in text for text in texts)
        assert any(text == 'Bulks\n%d\n' % dr.num_bulks_ for text in texts)
        assert axvals.patches
        assert axvals.spines['top'].get_visible() is False
        assert axvals.spines['right'].get_visible() is False
        assert axvals.spines['bottom'].get_visible() is False
        assert axvals.spines['left'].get_visible() is True

        stats = '\n'.join(artist.get_text() for artist in tree._stats_artists)
        assert 'Full' in stats
        assert 's' in stats
        assert 'missing' not in stats
    finally:
        plt.close('all')


def test_forest_plot_reports_missing_edges():
    rng = np.random.RandomState(1)
    X = np.ascontiguousarray(
        np.vstack([rng.randn(20, 2), rng.randn(20, 2) + 100.]),
        dtype=np.float64)
    dr = _fit(X, max_ranking=3)
    missing = len(X) - 1 - dr.num_edges_
    assert missing > 0

    plt.close('all')
    tree = _interactive_tree(dr)
    try:
        stats = '\n'.join(artist.get_text() for artist in tree._stats_artists)
        lines = stats.split('\n')
        assert 'Full' not in stats
        assert lines[0].endswith(' s')
        plural = 's' if missing > 1 else ''
        assert lines[1] == 'missing %d edge%s' % (missing, plural)
        axvals_texts = ' '.join(t.get_text() for t in tree.axs[1, 0].texts)
        assert 'missing' not in axvals_texts
    finally:
        plt.close('all')


def test_hint_keeps_ids_and_separates_point_from_cluster():
    X = _blob()
    dr = _fit(X)

    plt.close('all')
    tree = _interactive_tree(dr)
    try:
        range_ = tree.qty_slider.val
        clustered = None
        outlier = None
        for ind in range(len(X)):
            pc, point_depth, outlier_pc = tree.get_cluster(ind, np.inf, range_)
            if clustered is None and pc >= 0:
                clustered = (ind, pc, point_depth)
            if outlier is None and pc < 0 and outlier_pc >= 0:
                outlier = (ind, outlier_pc)
            if clustered is not None and outlier is not None:
                break

        assert clustered is not None
        ind, pc, point_depth = clustered
        text = tree._hint_text(ind, range_)
        lines = text.split('\n')
        assert lines[0] == 'point %d · clustered' % ind
        assert lines[1].startswith('joined ')
        assert 'depth %d/%d' % (point_depth, tree.clusters_depth_[pc]) in lines[1]
        assert lines[2] == ''
        assert lines[3] == 'cluster %d · %d points' % (pc, tree._sizes_arr[pc])
        assert lines[4].startswith('formed ')
        assert 'xx%' not in text
        assert 'dis:' not in text

        if outlier is not None:
            ind, pc = outlier
            text = tree._hint_text(ind, range_)
            lines = text.split('\n')
            assert lines[0] == 'point %d · outlier' % ind
            assert lines[1].startswith('joined ')
            assert lines[3] == 'group %d · %d points' % (pc, tree._sizes_arr[pc])
    finally:
        plt.close('all')
