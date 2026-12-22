# cython: language_level=3
# cython: boundscheck=False
# cython: nonecheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# cython: cdivision=True

# group structure that can become a cluster
# Author: Pavel Artamonov
# License: 3-clause BSD

import numpy as np
cimport numpy as np

import logging

cdef np.double_t _group_PRECISION = 0.0000001
cdef int _variant = 0  # 0 recip, 1 weighted recip, 2 weighted connections
cdef int _height_variant = 0  # 0 area, 1 cluster, 2 shell, 3 edges, 4 shell_plus
cdef int _l_variant = 0  # 0 L1, 1 L2, 2 two_border, 4 L_side_L2, 5 edges_border, 6 oedges_border, 7 sum_edges_border, 8 edges+1_border, 11 no_ls, 12 add_oedges_border

cdef set_precision(np.double_t prec):
    _group_PRECISION = prec

def set_reciprocal_variant(name):
    """Choose which saved sum ``will_cluster`` reads.

    ``sum_reciprocals`` adds ``1/v`` when either side clusterizes.
    ``sum_weighted_reciprocals`` adds ``N_side / (N v)`` for each
    clusterizing side, with ``N`` the whole connection.
    Both test ``L_1 sum >= L N_1 D / N_2``.

    ``sum_weighted_connections`` adds ``N_side v / N`` for each
    clusterizing side and tests
    ``L_1 sum(n_i d_i / N_i) >= L N_1 D / N_2``.

    ``sum_ni_sq`` tests ``L sum(n_i^2) <= N_1 N_2 L_side``.
    ``sum_ni_sq_di`` tests ``L sum(n_i^2 d_i) <= D N_1 N_2 L_side``.
    ``sum_ni_sq_flip`` tests ``L_side sum(n_i^2) <= N_1 N_2 L``.
    ``sum_ni_sq_di_flip`` tests ``L_side sum(n_i^2 d_i) <= D N_1 N_2 L``.
    """
    global _variant
    if name == 'sum_reciprocals':
        _variant = 0
    elif name == 'sum_weighted_reciprocals':
        _variant = 1
    elif name == 'sum_weighted_connections':
        _variant = 2
    elif name == 'sum_product_reciprocals':
        _variant = 3
    elif name == 'sum_weighted_reciprocal_area_dis':
        _variant = 4
    elif name == 'sum_weighted_reciprocal_area':
        _variant = 5
    elif name == 'sum_weighted_height_dis':
        _variant = 6
    elif name == 'sum_weighted_height':
        _variant = 7
    elif name == 'sum_reciprocals2':
        _variant = 8
    elif name == 'sum_ni_sq':
        _variant = 9
    elif name == 'sum_ni_sq_di':
        _variant = 10
    elif name == 'sum_ni_sq_di_flip':
        _variant = 11
    elif name == 'sum_ni_sq_flip':
        _variant = 12
    else:
        raise ValueError(name)

def get_reciprocal_variant():
    if _variant == 1:
        return 'sum_weighted_reciprocals'
    if _variant == 2:
        return 'sum_weighted_connections'
    if _variant == 3:
        return 'sum_product_reciprocals'
    if _variant == 4:
        return 'sum_weighted_reciprocal_area_dis'
    if _variant == 5:
        return 'sum_weighted_reciprocal_area'
    if _variant == 6:
        return 'sum_weighted_height_dis'
    if _variant == 7:
        return 'sum_weighted_height'
    if _variant == 8:
        return 'sum_reciprocals2'
    if _variant == 9:
        return 'sum_ni_sq'
    if _variant == 10:
        return 'sum_ni_sq_di'
    if _variant == 11:
        return 'sum_ni_sq_di_flip'
    if _variant == 12:
        return 'sum_ni_sq_flip'
    return 'sum_reciprocals'

def set_height_variant(name):
    """Choose which path sum stands in for L.

    ``area`` is the path sum of every point up to this node.
    ``cluster`` is that sum restricted to points inside the cluster.
    ``shell`` is ``area - cluster``.
    ``shell_plus`` is ``area + size`` on each side.
    ``edges`` keeps the link count, for comparison.
    ``uniq_edges`` is ``D * edges - sum(d_i)`` of unique links.
    ``uniq_sizes`` is ``D * N - sum(n_i d_i)`` of clusterizing sides.

    ``edges`` in ``new_form`` / ``old_shells`` becomes this side's value.
    ``edges + oedges`` becomes the sum of both sides.
    """
    global _height_variant
    if name == 'edges':
        _height_variant = 0
    elif name == 'area':
        _height_variant = 1
    elif name == 'cluster':
        _height_variant = 2
    elif name == 'shell':
        _height_variant = 3
    elif name == 'shell_plus':
        _height_variant = 4
    elif name == 'uniq_shell':
        _height_variant = 5
    elif name == 'uniq_shell_plus':
        _height_variant = 6
    elif name == 'none':
        _height_variant = 7
    elif name == 'uniq_edges':
        _height_variant = 8
    elif name == 'uniq_sizes':
        _height_variant = 9
    else:
        raise ValueError(name)

def get_height_variant():
    if _height_variant == 1:
        return 'area'
    if _height_variant == 2:
        return 'cluster'
    if _height_variant == 3:
        return 'shell'
    if _height_variant == 4:
        return 'shell_plus'
    if _height_variant == 5:
        return 'uniq_shell'
    if _height_variant == 6:
        return 'uniq_shell_plus'
    if _height_variant == 7:
        return 'none'
    if _height_variant == 8: # the best
        return 'uniq_edges'
    if _height_variant == 9:
        return 'uniq_sizes'
    return 'edges'

def set_l_variant(name):
    """Choose how ``L`` and ``L_side`` are filled in ``will_cluster``.

    ``L1`` keeps this side in ``L_side`` and ``L = L1 + L2``.
    ``L2`` sets ``L2 = border`` and ``L = L1 + L2``.
    ``two_border`` sets ``L2 = 2 * border`` and ``L = L2``.
    ``one_border`` sets ``L2 = border`` and ``L = L2``.
    ``L_side_L2`` puts the other side in ``L_side`` and ``L = L1``.
    ``edges_border`` sets ``L2 = border * edges`` and ``L = L2``.
    ``oedges_border`` sets ``L2 = border * oedges`` and ``L = L2``.
    ``sum_edges_border`` sets ``L2 = border * (edges + oedges)`` and ``L = L2``.
    ``edges+1_border`` sets ``L2 = border * (edges + 1)`` and ``L = L2``.
    ``osize_border`` sets ``L2 = border * osize`` and ``L = L2``.
    ``other_cluster`` keeps ``L_side = L1`` and sets ``L = L2``.
    ``no_ls`` sets ``L_side = L1 = L2 = L = 1``.
    ``add_oedges_border`` sets ``L2 = border * oedges`` and ``L = L1 + L2``.
    """
    global _l_variant
    if name == 'L1':
        _l_variant = 0
    elif name == 'add_border':
        _l_variant = 1
    elif name == 'two_border':
        _l_variant = 2
    elif name == 'one_border':
        _l_variant = 3
    elif name == 'Flip':
        _l_variant = 4
    elif name == 'edges_border':
        _l_variant = 5
    elif name == 'oedges_border':
        _l_variant = 6
    elif name == 'sum_edges_border':
        _l_variant = 7
    elif name == 'edges+1_border':
        _l_variant = 8
    elif name == 'osize_border':
        _l_variant = 9
    elif name == 'other_cluster':
        _l_variant = 10
    elif name == 'no_ls':
        _l_variant = 11
    elif name == 'add_oedges_border':
        _l_variant = 12
    else:
        raise ValueError(name)

def get_l_variant():
    if _l_variant == 1:
        return 'add_border'
    if _l_variant == 2:
        return 'two_border'
    if _l_variant == 3:
        return 'one_border'
    if _l_variant == 4:
        return 'Flip'
    if _l_variant == 5:
        return 'edges_border'
    if _l_variant == 6:
        return 'oedges_border'
    if _l_variant == 7:
        return 'sum_edges_border'
    if _l_variant == 8:
        return 'edges+1_border'
    if _l_variant == 9:
        return 'osize_border'
    if _l_variant == 10:
        return 'other_cluster'
    if _l_variant == 11:
        return 'no_ls'
    if _l_variant == 12:
        return 'add_oedges_border'
    return 'L1'

def allocate_buffer_clusters(np.intp_t num_points):
    return np.empty((num_points - 1), dtype=np.intp)

def allocate_buffer_sizes(np.intp_t num_points):
    return np.empty((num_points - 1), dtype=np.intp)

cdef class Group:

    cdef np.intp_t points(self):
        return self._size

    cdef np.intp_t uniq_edges(self):  # edges are negative until proven clusters
        return self._neg_uniq_edges if self._neg_uniq_edges >= 0 else -self._neg_uniq_edges

    @staticmethod
    cdef np.intp_t will_cluster(np.intp_t size, np.intp_t edges, GroupNode* node,
                                 np.double_t border,
                                 np.intp_t osize, np.intp_t oedges, GroupNode* onode):
        cdef np.intp_t is_cluster
        cdef np.double_t variant, new_form, old_shells, L1, L2, L, L_side
        assert (edges > 0 and (oedges > 0 or (oedges == 0 and osize == 1)))

        if border <= 0:
            return edges

        # L_1 is this side. L is both sides. A point contributes height 0.

        if _height_variant == 1:
            L1 = <np.double_t>node.area_height
            L2 = <np.double_t>onode.area_height
        elif _height_variant == 2:
            L1 = <np.double_t>node.cluster_height
            L2 = <np.double_t>onode.cluster_height
        elif _height_variant == 3:
            L1 = <np.double_t>(node.area_height - node.cluster_height)
            L2 = <np.double_t>(onode.area_height - onode.cluster_height)
        elif _height_variant == 4:
            L1 = <np.double_t>node.area_height + size
            L2 = <np.double_t>onode.area_height + osize
        elif _height_variant == 5:
            L1 = <np.double_t>node.cum_clustering
            L2 = <np.double_t>onode.cum_clustering
        elif _height_variant == 6:
            L1 = <np.double_t>node.cum_clustering + edges
            L2 = <np.double_t>onode.cum_clustering + oedges
        elif _height_variant == 7:
            L1 = <np.double_t>1
            L2 = <np.double_t>0
        elif _height_variant == 8: # the best
            L1 = <np.double_t>border*edges -  node.sum_uniqs
            L2 = <np.double_t>border*oedges - onode.sum_uniqs
        elif _height_variant == 9:
            L1 = <np.double_t>border*size -  node.sum_ni_di
            L2 = <np.double_t>border*osize - onode.sum_ni_di
        else:
            L1 = <np.double_t>edges
            L2 = <np.double_t>oedges


        L_side = L1
        if _l_variant == 1: # add_border
            L2 = border
            L = L1 + L2
        elif _l_variant == 2: # two_border
            L2 = 2*border
            L = L2
        elif _l_variant == 3: # one_border
            L2 = border
            L = L2
        elif _l_variant == 4: # Flip
            L = L1
            L_side = L2
        elif _l_variant == 5: # edges_border
            L2 = border * edges
            L = L2
        elif _l_variant == 6: # oedges_border
            L2 = border * oedges
            L = L2
        elif _l_variant == 7: # sum_edges_border
            L2 = border * (oedges + edges)
            L = L2
        elif _l_variant == 8: # edges+1_border
            L2 = border * (edges+1)
            L = L2
        elif _l_variant == 9: # osize_border
            L2 = border * osize
            L = L2
        elif _l_variant == 10: # other_cluster
            L = L2
        elif _l_variant == 11: # No Ls
            L_side = L1 = 1.
            L2 = 1.
            L = 1.
        elif _l_variant == 12: # add_oedges_border
            L2 = border * oedges
            L = L1 + L2
        else: # L1
            L = L1 + L2


        if _variant == 3:
            variant = node.sum_product_reciprocals
            new_form = border / osize * L * variant
            old_shells = 1. * size * L_side
        elif _variant == 2:
            # L_side * sum(n_i d_i / N_i) >= L * N_1 * D / N_2
            variant = node.sum_weighted_connections
            new_form = 1. * L_side * border * size
            old_shells = 1. * variant * L * osize
        elif _variant == 1:
            variant = node.sum_weighted_reciprocals # the best
            new_form = border * osize * L_side * variant
            old_shells = 1. * size * L
        elif _variant == 4:
            # L1 * D*A_2 sum (n_i / d_i * A_i) >= N_1 * L
            variant = node.sum_weighted_reciprocal_area_dis
            new_form = border * (onode.area_height + osize) * L_side * variant
            old_shells = 1. * size * L
        elif _variant == 5:
            # L1 * A_2 sum (n_i / A_i) >= N_1 * L
            variant = node.sum_weighted_reciprocal_area
            new_form = (onode.area_height + osize) * L_side * variant
            old_shells = 1. * size * L
        elif _variant == 6:
            # L1 * D sum (n_i / d_i * h_i) >= N_1 * L
            variant = node.sum_weighted_height_dis
            new_form = border * L_side * variant
            old_shells = 1. * size * L
        elif _variant == 7:
            # L1 * sum (n_i / h_i) >= N_1 * L
            variant = node.sum_weighted_height
            new_form = 1. * L_side * variant
            old_shells = 1. * size * L
        elif _variant == 8:
            # L1 * N_2 D sum (1 / d_i) >= N_1 * L
            variant = node.sum_reciprocals2
            new_form = border * osize * L_side * variant
            old_shells = 1. * size * L
        elif _variant == 9:
            # L * sum(n_i^2) <= N_1 * N_2 * L_side
            variant = node.sum_ni_sq
            old_shells = L * variant
            new_form = 1. * size * osize * L_side
        elif _variant == 10:
            # L * sum(n_i^2 * d_i) <= N_1 * N_2 * L_side * border
            variant = node.sum_ni_sq_di
            old_shells = L * variant
            new_form = 1. * size * osize * L_side * border
        elif _variant == 11: # for uniq_sizes
            # L * sum(n_i^2 * d_i) <= N_2 * L_side * border
            variant = node.sum_ni_sq_di
            old_shells = L * variant
            new_form = 1. * osize * L_side * border
        elif _variant == 12: # for uniq_sizes
            # L * sum(n_i^2 * d_i) <= N_2 * L_side * border
            variant = node.sum_ni_di
            old_shells = L * variant
            new_form = 1. * osize * L_side * border
        else:#######################
            variant = node.sum_reciprocals
            new_form = border * osize * L_side * variant
            old_shells = 1. * size * L

        is_cluster = -edges if new_form + _group_PRECISION >= old_shells else edges


        logger = logging.getLogger(__package__)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                '%.2f is_cluster %.2f %s %.1f ? %.1f sum %.2f clusters %s SSS %s vs oclusters %s oSSS %s; H %s %s h %s %s uH %s %s L1 %.1f L2 %.1f side %.1f',
                border,
                new_form / (old_shells + _group_PRECISION),
                is_cluster < 0,
                new_form, old_shells,
                variant,
                edges, size, oedges, osize,
                node.area_height, onode.area_height,
                node.cluster_height, onode.cluster_height,
                node.cum_clustering, onode.cum_clustering,
                L1, L2, L_side
            )

        return is_cluster  # negative if clustered

    @staticmethod
    cdef np.intp_t aggregate(np.intp_t size, np.intp_t edges_and_clustering, GroupNode* node,
                              np.double_t v,
                              np.intp_t osize, np.intp_t oedges_and_clustering, GroupNode* onode):
        # clustering => edges_and_clustering are negative
        # this is parent node, it is always positive # of clusters

        cdef np.intp_t res, area_x, area_y
        cdef np.double_t n_whole, weighted_x, weighted_y

        res = (0 if edges_and_clustering < 0 else edges_and_clustering) \
            + (0 if oedges_and_clustering < 0 else oedges_and_clustering) \
            + (1 if (edges_and_clustering < 0 or oedges_and_clustering < 0) else 0)

        same_parent_points = size * (edges_and_clustering < 0) \
                           + osize * (oedges_and_clustering < 0)

        # 1 / di sum per linked
        node.sum_reciprocals = (0 if edges_and_clustering < 0 else node.sum_reciprocals) \
                             + (0 if oedges_and_clustering < 0 else onode.sum_reciprocals) \
                             + ((1. / v) if same_parent_points != 0 else 0)

        # 1 / di sum per cluster
        node.sum_reciprocals2 = ((1. / v) if edges_and_clustering < 0 else node.sum_reciprocals) \
                              + ((1. / v) if oedges_and_clustering < 0 else onode.sum_reciprocals)

        node.cum_clustering = (0 if edges_and_clustering < 0 else node.cum_clustering + edges_and_clustering) \
                            + (0 if oedges_and_clustering < 0 else onode.cum_clustering + oedges_and_clustering) \
                            + (1 if (edges_and_clustering < 0 or oedges_and_clustering < 0) else 0)

        node.sum_uniqs = (0 if edges_and_clustering < 0 else node.sum_uniqs) \
                        + (0 if oedges_and_clustering < 0 else onode.sum_uniqs) \
                        + (v if (edges_and_clustering < 0 or oedges_and_clustering < 0) else 0)

        # ni^2 sum per cluster
        node.sum_ni_sq = (pow(size, 2) if edges_and_clustering < 0 else node.sum_ni_sq) \
                            + (pow(osize, 2) if oedges_and_clustering < 0 else onode.sum_ni_sq)

        # ni^2 * di sum per cluster
        node.sum_ni_sq_di = (pow(size, 2)*v if edges_and_clustering < 0 else node.sum_ni_sq_di) \
                               + (pow(osize, 2)*v if oedges_and_clustering < 0 else onode.sum_ni_sq_di)

        # ni * di sum per cluster
        node.sum_ni_di = (1.*size*v if edges_and_clustering < 0 else node.sum_ni_di) \
                               + (1.*osize*v if oedges_and_clustering < 0 else onode.sum_ni_di)


        n_whole = <np.double_t>(size + osize)

        # L1 * D sum (n_i / d_i * h_i) >= N_1 * L
        if edges_and_clustering < 0:
            weighted_x = size / v if v != 0. else 0.
        else:
            weighted_x = node.sum_weighted_height_dis
        if oedges_and_clustering < 0:
            weighted_y = osize / v if v != 0. else 0.
        else:
            weighted_y = onode.sum_weighted_height_dis
        node.sum_weighted_height_dis = weighted_x + weighted_y

        # L1 * sum (n_i / h_i) >= N_1 * L
        if edges_and_clustering < 0:
            weighted_x = size / v if v != 0. else 0.
        else:
            weighted_x = node.sum_weighted_height + node.sum_weighted_reciprocals
        if oedges_and_clustering < 0:
            weighted_y = osize / v if v != 0. else 0.
        else:
            weighted_y = onode.sum_weighted_height + onode.sum_weighted_reciprocals
        node.sum_weighted_height = weighted_x + weighted_y

        # Path sum of every point up to this node: each side's paths, plus one
        # step for each of its points. An absorbed side is rebased the same way.
        # A side that does not join keeps the path sum already stored under it.
        area_x = node.area_height
        area_y = onode.area_height
        node.cluster_height = ((area_x) if edges_and_clustering < 0 else node.cluster_height) \
                             + ((area_y) if oedges_and_clustering < 0 else onode.cluster_height)
        # print('cluster_height %s = %s %s %s + %s %s %S', node.cluster_height,
        #     area_x, edges_and_clustering < 0, node.cluster_height,
        #     area_y, oedges_and_clustering < 0, onode.cluster_height,
        #     )
        node.area_height = area_x + area_y + size + osize

        # N_side / (N v) for each side that clusterizes. N is the whole connection.
        # A side that does not clusterize keeps the sum it already stored.
        n_whole = <np.double_t>(size + osize)
        if edges_and_clustering < 0:
            weighted_x = size / (v * n_whole) if v != 0. else 0.
        else:
            weighted_x = node.sum_weighted_reciprocals
        if oedges_and_clustering < 0:
            weighted_y = osize / (v * n_whole) if v != 0. else 0.
        else:
            weighted_y = onode.sum_weighted_reciprocals
        node.sum_weighted_reciprocals = weighted_x + weighted_y

        # L1 * A_2 sum (n_i / d_i A_i) >= N_1 * L
        if edges_and_clustering < 0:
            weighted_x = size / (v * (area_x + size)) if v != 0. else 0.
        else:
            weighted_x = node.sum_weighted_reciprocal_area_dis
        if oedges_and_clustering < 0:
            weighted_y = osize / (v * (area_y + osize)) if v != 0. else 0.
        else:
            weighted_y = onode.sum_weighted_reciprocal_area_dis
        node.sum_weighted_reciprocal_area_dis = weighted_x + weighted_y

        # L1 * A_2 sum (n_i / A_i) >= N_1 * L
        if edges_and_clustering < 0:
            weighted_x = size / (1. * area_x + size) if v != 0. else 0.
        else:
            weighted_x = node.sum_weighted_reciprocal_area
        if oedges_and_clustering < 0:
            weighted_y = osize / (1. * area_y + osize) if v != 0. else 0.
        else:
            weighted_y = onode.sum_weighted_reciprocal_area
        node.sum_weighted_reciprocal_area = weighted_x + weighted_y


        # n_i * d_i / N for each side that clusterizes. N is the whole connection.
        # A side that does not clusterize keeps the sum it already stored.
        if edges_and_clustering < 0:
            weighted_x = size * v / n_whole if v != 0. else 0.
        else:
            weighted_x = node.sum_weighted_connections
        if oedges_and_clustering < 0:
            weighted_y = osize * v / n_whole if v != 0. else 0.
        else:
            weighted_y = onode.sum_weighted_connections
        node.sum_weighted_connections = weighted_x + weighted_y

        if edges_and_clustering < 0:
            weighted_x = size * n_whole / v if v != 0. else 0.
        else:
            weighted_x = node.sum_product_reciprocals
        if oedges_and_clustering < 0:
            weighted_y = osize * n_whole / v if v != 0. else 0.
        else:
            weighted_y = onode.sum_product_reciprocals
        node.sum_product_reciprocals = weighted_x + weighted_y

        return res
