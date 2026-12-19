"""Compare a lone point counting as one edge.

``y_size == 1`` starts with ``_y_is_cluster = 0``. ``_outlier_affects``
sets that to 1 before the other side is tested.

Each case is fit twice. Left columns are ``_outlier_affects`` on
(``_y_is_cluster = 1``). Right columns are off (``_y_is_cluster = 0``).

* clusters — amount of flat clusters in ``labels_`` (noise excluded)
* outliers — points labeled ``-1``
* clusterisation — hierarchy sides that clusterized (``clusters < 0``)
* big — clusters with more than 500 points (chameleon)
"""
import numpy as np
from sklearn import datasets
from sklearn.metrics import adjusted_rand_score

from druhg import DRUHG, Buffer
from druhg._druhg_group import set_height_variant, set_l_variant, set_reciprocal_variant
from druhg._druhg_label import set_outlier_affects

set_reciprocal_variant('sum_reciprocals2')
set_height_variant('uniq_edges')
set_l_variant('L1')


def clusterisation_amount(clusters):
    """How many hierarchy sides decided to clusterize."""
    return int(np.count_nonzero(np.asarray(clusters) < 0))


def _score(dr, target=None):
    labels = np.asarray(dr.labels_)
    clusters = np.asarray(dr.buffers_[Buffer.CLUSTERS.value])
    values, counts_arr = np.unique(labels, return_counts=True)
    n_clusters = int(np.count_nonzero(values >= 0))
    outliers = int(counts_arr[values < 0].sum()) if np.any(values < 0) else 0
    amount = clusterisation_amount(clusters)
    ari = None if target is None else adjusted_rand_score(target, labels)
    counts = tuple(sorted(counts_arr.tolist()))
    big = int(np.count_nonzero((values >= 0) & (counts_arr > 500)))
    return n_clusters, outliers, amount, ari, counts, big


def _fit(builder, kwargs):
    XX, y = builder()
    dr = DRUHG(verbose=False, **kwargs)
    dr.fit(XX)
    labels = np.asarray(dr.labels_).copy()
    clusters = np.asarray(dr.buffers_[Buffer.CLUSTERS.value]).copy()
    return _score(dr, y), labels, clusters


def _line(size=4, scale=1.):
    def build():
        return np.array([[0., i * scale] for i in range(size)]), None
    return build


def _square(size=10, scale=5.):
    def build():
        rng = np.random.RandomState(0)
        XX = np.array([[scale * i, scale * j] for i in range(size) for j in range(size)])
        rng.shuffle(XX)
        return XX, None
    return build


def _cube(size=5, scale=1.):
    def build():
        rng = np.random.RandomState(0)
        XX = np.array([
            [i * scale, j * scale, k * scale]
            for i in range(size) for j in range(size) for k in range(size)
        ])
        rng.shuffle(XX)
        return XX, None
    return build


def _ursa_chart(ra_deg, dec_deg):
    radius = 90.0 - dec_deg
    theta = np.deg2rad(ra_deg)
    return (-radius * np.sin(theta), radius * np.cos(theta))


def _ursae():
    major = np.array([
        _ursa_chart(165.932, 61.751),
        _ursa_chart(165.460, 56.382),
        _ursa_chart(178.457, 53.695),
        _ursa_chart(183.856, 57.033),
        _ursa_chart(193.507, 55.960),
        _ursa_chart(200.981, 54.925),
        _ursa_chart(201.306, 54.988),
        _ursa_chart(206.886, 49.313),
    ])
    minor = np.array([
        _ursa_chart(37.946, 89.264),
        _ursa_chart(263.054, 86.586),
        _ursa_chart(251.492, 82.037),
        _ursa_chart(236.014, 77.794),
        _ursa_chart(244.377, 75.755),
        _ursa_chart(222.677, 74.156),
        _ursa_chart(230.182, 71.834),
    ])
    return np.vstack([major, minor]), None


def _iris():
    iris = datasets.load_iris()
    return iris['data'], iris['target']


def _zero_distances():
    rng = np.random.RandomState(0)
    XX = [[0., 5.]] * 90 + [[0., i] for i in range(2000)]
    XX = np.array(XX, dtype=float)
    rng.shuffle(XX)
    return XX, None


CASES = [
    ('2and3', lambda: (np.array([[0., 0.], [1., 1.], [13., 2.], [14., 1.], [15., 2.]]), None),
     dict(algorithm='slow', max_ranking=200, limitL=1, limitH=1000, do_edges=True)),
    ('rightangle', lambda: (np.array([[0., 0.], [1., 0.], [0., 1.]]), None),
     dict(algorithm='slow', max_ranking=200, limitL=1, limitH=1000, do_edges=True)),
    ('equilateral', lambda: (np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]), None),
     dict(algorithm='slow', max_ranking=200, limitL=1, limitH=1000, do_edges=True)),
    ('line4', _line(4), dict(max_ranking=50, limitL=1, limitH=4, do_edges=True)),
    ('line5', _line(5), dict(max_ranking=50, limitL=1, limitH=5, do_edges=True)),
    ('line6', _line(6), dict(max_ranking=50, limitL=1, limitH=6, do_edges=True)),
    ('line100', _line(100), dict(max_ranking=50, limitL=1, limitH=100, do_edges=True)),
    ('square', _square(), dict(max_ranking=2000, algorithm='slow', limitL=1, limitH=100, do_edges=True)),
    ('squares_two', lambda: (np.array(
        [[i, j] for i in range(6) for j in range(6)]
        + [[12 + i, j] for i in range(6) for j in range(6)]
     ), None), dict(max_ranking=200, do_edges=True)),
    ('t', lambda: (np.array([[0., i] for i in range(1, 10)] + [[j, 0.] for j in range(-9, 10)]), None),
     dict(max_ranking=200, algorithm='slow')),
    ('t_cross', lambda: (np.array(
        [[j, 0.] for j in range(-10, 10)]
        + [[0., i] for i in range(1, 10)]
        + [[0., i - 10] for i in range(1, 10)]
    ), None), dict(max_ranking=200)),
    ('cube', _cube(), dict(algorithm='slow', max_ranking=200, limitL=1, limitH=62, do_edges=True)),
    ('square_bomb', lambda: (np.array(
        [[0., k] for k in range(1, 6)]
        + [[i, j] for i in range(-3, 4) for j in range(-6, 1)]
    ), None), dict(algorithm='slow', max_ranking=200, limitL=1, limitH=54, do_edges=True)),
    ('iris', _iris, dict(max_ranking=50)),
    ('copycat', lambda: (np.zeros((100, 1)), None),
     dict(max_ranking=200, limitL=1, do_edges=True)),
    ('copycats2', lambda: (np.concatenate(([[0]] * 10, [[1]] * 10)), None),
     dict(max_ranking=200, limitL=1, do_edges=True)),
    ('copycats3', lambda: (np.concatenate(([[0]] * 100, [[1]] * 100, [[3]] * 5, [[4]] * 5)), None),
     dict(max_ranking=10, limitL=1, limitH=250, do_edges=True)),
    ('zero_distances', _zero_distances, dict(max_ranking=200)),
    ('ursae', _ursae, dict(max_ranking=50)),
]


def _load_cases():
    extra = []
    blobs = np.load('druhg/tests/three_blobs.npy')
    extra.append(('three_blobs', lambda: (blobs, None), dict(max_ranking=3550)))
    clusterable = np.load('druhg/tests/clusterable_data.npy')
    extra.append(('clusterable', lambda: (clusterable, None),
                  dict(max_ranking=1000, size_range=[0.05, 0.25])))
    import pandas as pd
    compound = pd.read_csv('druhg/tests/Compound.csv', sep=',', header=None).drop(2, axis=1)
    compound = np.array(compound)
    extra.append(('compound', lambda: (compound, None),
                  dict(max_ranking=1550, limitL=3, limitH=len(compound))))
    import pandas as pd
    chameleon = np.array(pd.read_csv('druhg/tests/chameleon.csv', sep='\t', header=None))
    n_cham = len(chameleon)
    extra.append(('chameleon', lambda data=chameleon: (data, None),
                  dict(max_ranking=4200, limitL=1, limitH=n_cham, algorithm='slow')))
    extra.append(('chameleon_q', lambda data=chameleon: (data, None),
                  dict(max_ranking=1200, limitL=1, limitH=n_cham // 4, algorithm='slow')))
    return extra


def run():
    cases = list(CASES) + _load_cases()
    print('variant sum_reciprocals2  height uniq_edges  L1')
    print(f'{"case":<16} {"clu":>4} {"out":>5} {"amt":>5}   {"clu0":>4} {"out0":>5} {"amt0":>5}  {"d_amt":>5}  note')
    print('left: _y_is_cluster=1   right: _y_is_cluster=0')
    changed = 0
    for name, builder, kwargs in cases:
        set_outlier_affects(True)
        on, labels_on, clusters_on = _fit(builder, kwargs)
        set_outlier_affects(False)
        off, labels_off, clusters_off = _fit(builder, kwargs)
        d_amt = on[2] - off[2]
        same = np.array_equal(labels_on, labels_off) and np.array_equal(clusters_on, clusters_off)
        if not same:
            changed += 1
        note = '' if same else f'CHANGED ari {adjusted_rand_score(labels_on, labels_off):.3f}'
        if on[3] is not None:
            note = (note + ' ' if note else '') + f'vs truth {on[3]:.3f}/{off[3]:.3f}'
        print(f'{name:<16} {on[0]:4d} {on[1]:5d} {on[2]:5d}   {off[0]:4d} {off[1]:5d} {off[2]:5d}  {d_amt:5d}  {note}')
    print(f'changed {changed} / {len(cases)}')


L_VARIANTS = (
    'L1', 'add_border', 'two_border', 'one_border',
    'edges_border', 'oedges_border',
    'sum_edges_border', 'edges+1_border', 'osize_border', 'other_cluster',
    'no_ls',
)
HEIGHT_VARIANTS = ('uniq_edges', 'uniq_sizes')
RECIPROCALS = (
    'sum_reciprocals', 'sum_reciprocals2', 'sum_weighted_reciprocals',
    'sum_ni_sq', 'sum_ni_sq_di', 'sum_ni_sq_flip', 'sum_ni_sq_di_flip',
)
OUTLIER_FLAGS = (True, False)
# Current switches in test_druhg.py: one_border, sum_weighted_reciprocals, uniq_edges, outlier off.
DEFAULT_CONFIG = ('one_border', 'sum_weighted_reciprocals', 'uniq_edges', False)


def _config_tag(l_name, recip, height, outlier):
    return f'{l_name} {recip} {height} out={int(outlier)}'


def _format_metrics(score, show_big=False):
    ari = '' if score[3] is None else f'  ari {score[3]:.3f}'
    big = f'  big {score[5]}' if show_big else ''
    return f'clusters {score[0]:4d}  out {score[1]:5d}  amt {score[2]:5d}{big}{ari}'


def _configs():
    return [
        (l_name, recip, height, outlier)
        for l_name in L_VARIANTS
        for recip in RECIPROCALS
        for height in HEIGHT_VARIANTS
        for outlier in OUTLIER_FLAGS
    ]


def run_grid():
    """Fit every case on the formula grid.

    One line when every config yields the same labels. Otherwise one line
    per set of configs that share those labels. ``clusters`` is the amount
    of flat clusters. ``overall`` sums hierarchy sides that clusterized
    (``clusters < 0``) across the regular tests. Chameleon and the infinite
    line are reported beside that sum. The closing table is iris ARI and
    how many cases differ from ``one_border`` / ``sum_weighted_reciprocals``
    / ``uniq_edges`` / outlier off.
    """
    cases = list(CASES) + _load_cases()
    configs = _configs()
    differ_from_default = {cfg: 0 for cfg in configs}
    iris_ari = {}
    overall = {cfg: 0 for cfg in configs}
    watched = ('line5', 'line100', 'chameleon', 'chameleon_q')
    watch_scores = {name: {} for name in watched}

    print(
        'grid l={' + ', '.join(L_VARIANTS) + '}  '
        'reciprocal={' + ', '.join(RECIPROCALS) + '}  '
        'height={' + ', '.join(HEIGHT_VARIANTS) + '}  '
        'outlier={True, False}'
    )
    for name, builder, kwargs in cases:
        results = []
        for l_name, recip, height, outlier in configs:
            set_l_variant(l_name)
            set_reciprocal_variant(recip)
            set_height_variant(height)
            set_outlier_affects(outlier)
            score, labels, _clusters = _fit(builder, kwargs)
            results.append((l_name, recip, height, outlier, score, labels, _clusters))

        groups = []
        for i, item in enumerate(results):
            placed = False
            for group in groups:
                if np.array_equal(results[group[0]][5], item[5]):
                    group.append(i)
                    placed = True
                    break
            if not placed:
                groups.append([i])

        show_big = name.startswith('chameleon')
        if len(groups) == 1:
            print(f'{name:<16} same  {_format_metrics(results[0][4], show_big)}', flush=True)
        else:
            print(f'{name:<16} {len(groups)} label groups', flush=True)
            for group in groups:
                scores = [results[i][4] for i in group]
                uniform = all(sc[:3] == scores[0][:3] and sc[5] == scores[0][5] for sc in scores)
                if uniform:
                    members = '; '.join(
                        _config_tag(*results[i][:4]) for i in group
                    )
                    print(
                        f'  {_format_metrics(scores[0], show_big)}  {members}',
                        flush=True,
                    )
                else:
                    for i in group:
                        print(
                            f'  {_format_metrics(results[i][4], show_big)}  '
                            f'{_config_tag(*results[i][:4])}',
                            flush=True,
                        )

        default_labels = next(
            item[5] for item in results if item[:4] == DEFAULT_CONFIG
        )
        for item in results:
            key = item[:4]
            if not np.array_equal(item[5], default_labels):
                differ_from_default[key] += 1
            if name == 'iris' and item[4][3] is not None:
                iris_ari[key] = item[4][3]
            if name in watch_scores:
                watch_scores[name][key] = item[4]
            if not name.startswith('chameleon'):
                overall[key] += item[4][2]

    print()
    print(
        'summary vs default '
        + ' / '.join((DEFAULT_CONFIG[0], DEFAULT_CONFIG[1], DEFAULT_CONFIG[2], f'outlier {DEFAULT_CONFIG[3]}'))
    )
    print('overall = sides that clusterized on the regular tests, chameleon excluded')
    print(f'{"l":<12} {"reciprocal":<22} {"height":<12} {"out":>5} {"iris_ari":>8} {"differ":>7} {"overall":>8}')
    for l_name, recip, height, outlier in configs:
        ari = iris_ari.get((l_name, recip, height, outlier))
        ari_s = '     n/a' if ari is None else f'{ari:8.3f}'
        n_differ = differ_from_default[(l_name, recip, height, outlier)]
        print(
            f'{l_name:<12} {recip:<22} {height:<12} {str(outlier):>5} {ari_s} {n_differ:7d} '
            f'{overall[(l_name, recip, height, outlier)]:8d}'
        )

    print()
    print('clusterisation during the run  (sides with clusters < 0; lower is leaner for the same labels)')
    print('overall sums that count on the regular tests. big = final clusters larger than 500 points')
    print(
        f'{"l":<12} {"reciprocal":<22} {"height":<12} {"out":>5} '
        f'{"line5":>6} {"line100":>7} {"cham":>6} {"cham_big":>8} '
        f'{"cham_q":>6} {"q_big":>6} {"overall":>8}'
    )
    for cfg in configs:
        l_name, recip, height, outlier = cfg
        line5 = watch_scores['line5'][cfg][2]
        line100 = watch_scores['line100'][cfg][2]
        cham = watch_scores['chameleon'][cfg]
        cham_q = watch_scores['chameleon_q'][cfg]
        print(
            f'{l_name:<12} {recip:<22} {height:<12} {str(outlier):>5} '
            f'{line5:6d} {line100:7d} {cham[2]:6d} {cham[5]:8d} '
            f'{cham_q[2]:6d} {cham_q[5]:6d} {overall[cfg]:8d}'
        )


INFINITE_LENGTHS = (16, 64, 256)


def run_infinite_line():
    """Unit-spaced chain, kept apart from the dataset grid.

    Columns are clusters/outliers/clusterisation at each length. A formula
    that absorbs the line makes clusterisation grow with the length.
    """
    configs = _configs()
    kwargs_for = {
        n: dict(max_ranking=50, limitL=1, limitH=n, do_edges=True)
        for n in INFINITE_LENGTHS
    }
    print()
    print('infinite line  unit spacing')
    print('cells are clusters/outliers/clusterisation')
    header = f'{"l":<12} {"reciprocal":<22} {"height":<12} {"out":>5}'
    for n in INFINITE_LENGTHS:
        header += f' {("n="+str(n)):>14}'
    print(header)
    for l_name, recip, height, outlier in configs:
        set_l_variant(l_name)
        set_reciprocal_variant(recip)
        set_height_variant(height)
        set_outlier_affects(outlier)
        cells = []
        for n in INFINITE_LENGTHS:
            score, _labels, _clusters = _fit(_line(n), kwargs_for[n])
            cells.append(f'{score[0]}/{score[1]}/{score[2]}')
        row = f'{l_name:<12} {recip:<22} {height:<12} {str(outlier):>5}'
        for cell in cells:
            row += f' {cell:>14}'
        print(row, flush=True)


if __name__ == '__main__':
    run_grid()
    run_infinite_line()
