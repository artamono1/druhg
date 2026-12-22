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
cdef int _old_variant = 0  # 0: base, 1: one_diff, 2: per_height, 3: per_layer
cdef int _new_variant = 0  # 0: base, 1: one_diff, 2: per_height, 3: per_layer

cdef set_precision(np.double_t prec):
    _group_PRECISION = prec

def set_old_variant(variant):
    """Choose the old-side term in ``will_cluster``.

    0: ``base``
    1: ``one_diff``
    2: ``per_height``
    3: ``per_layer``
    """
    global _old_variant
    _old_variant = int(variant)

def get_old_variant():
    return _old_variant

def set_new_variant(variant):
    """Choose the new-side term in ``will_cluster``.

    0: ``base``
    1: ``one_diff``
    2: ``per_height``
    3: ``per_layer``
    4: ``one_border``
    """
    global _new_variant
    _new_variant = int(variant)

def get_new_variant():
    return _new_variant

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
        assert (edges > 0 and (oedges > 0 or (oedges == 0 and osize == 1)))

        if border <= 0:
            return edges

        old_form = 1.
        new_form = 1.*osize*border

        if _old_variant == 0:
            old_form *= node.sum_ni_sq_di
        elif _old_variant == 1:
            old_form *= border * node.sum_ni_sq_di - node.sum_nidi_sq
        elif _old_variant == 2:
            old_form *= border * node.cumsum_ni_sq_di_hi_clusters - node.cumsum_nidi_sq_hi_clusters
        elif _old_variant == 3:
            old_form *= border * node.cumsum_ni_sq_di_hi_clusters - node.cumsum_ni_sq_di_sumv_clusters
        elif _old_variant == 4:
            old_form *= border*node.sum_ni_sq_di

        if _new_variant == 0:
            new_form *= size
        elif _new_variant == 1:
            new_form *= border*size - node.sum_ni_di
        elif _new_variant == 2:
            new_form *= border*node.cumsum_layers - node.cumsum_layers_heights
        elif _new_variant == 3:
            new_form *= border*node.cumsum_layers - node.cumsum_layers_edges
        elif _new_variant == 4:
            new_form *= border*size


############
        is_cluster = -edges if new_form + _group_PRECISION >= old_form else edges

        logger = logging.getLogger(__package__)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                '%.2f is_cluster %.2f %s %.1f > %.1f sum 1/di %.2f clusters %s SSS %s vs oclusters %s oSSS %s',
                border,
                new_form / (old_form + _group_PRECISION),
                abs(new_form) + _group_PRECISION >= abs(old_form),
                new_form, old_form,
                node.sum_reciprocals,
                edges, size, oedges, osize,
            )

        return is_cluster  # negative if clustered

    @staticmethod
    cdef np.intp_t aggregate(np.intp_t size, np.intp_t edges_and_clustering, GroupNode* node,
                              np.double_t v,
                              np.intp_t osize, np.intp_t oedges_and_clustering, GroupNode* onode):
        # clustering => edges_and_clustering are negative
        # this is parent node, it is always positive # of clusters

        cdef np.intp_t res

        res = (0 if edges_and_clustering < 0 else edges_and_clustering) \
            + (0 if oedges_and_clustering < 0 else oedges_and_clustering) \
            + (1 if (edges_and_clustering < 0 or oedges_and_clustering < 0) else 0)


############ edge/cluster contributes everytime including after a non-clusteration

        # non cluster layers sum
        node.cumsum_layers = 1.*size + osize \
                             + (0 if edges_and_clustering < 0 else node.cumsum_layers) \
                             + (0 if oedges_and_clustering < 0 else onode.cumsum_layers)

        node.cumsum_layers_heights = (1.*size*v if edges_and_clustering < 0 else node.cumsum_layers_heights + node.sum_ni_di) \
                                   + (1.*osize*v if oedges_and_clustering < 0 else onode.cumsum_layers_heights + onode.sum_ni_di)

        node.cumsum_layers_edges = 1.*(size + osize)*v \
                             + (0 if edges_and_clustering < 0 else node.cumsum_layers_edges) \
                             + (0 if oedges_and_clustering < 0 else onode.cumsum_layers_edges)


        # ni * di * Δhi sum per cluster
        node.cumsum_ni_di_hi_clusters = (v*size if edges_and_clustering < 0 else node.cumsum_ni_di_hi_clusters + node.sum_ni_di) \
                                      + (v*osize if oedges_and_clustering < 0 else onode.cumsum_ni_di_hi_clusters + onode.sum_ni_di)

        # ni^2 * di * Δhi sum per cluster
        node.cumsum_ni_sq_di_hi_clusters = (pow(size, 2)*v if edges_and_clustering < 0 else node.cumsum_ni_sq_di_hi_clusters + node.sum_ni_sq_di) \
                                      + (pow(osize, 2)*v if oedges_and_clustering < 0 else onode.cumsum_ni_sq_di_hi_clusters + onode.sum_ni_sq_di)

        # (ni * di)^2 * Δhi sum per cluster
        node.cumsum_nidi_sq_hi_clusters = (pow(v*size, 2) if edges_and_clustering < 0 else node.cumsum_nidi_sq_hi_clusters + node.sum_nidi_sq ) \
                                        + (pow(v*osize, 2) if oedges_and_clustering < 0 else onode.cumsum_nidi_sq_hi_clusters + onode.sum_nidi_sq)


        # ni^2 * di * sum_v  sum per cluster
        node.cumsum_ni_sq_di_sumv_clusters = (pow(v*size, 2) if edges_and_clustering < 0 else node.cumsum_ni_sq_di_sumv_clusters + v*node.sum_ni_sq_di) \
                                           + (pow(v*osize, 2) if oedges_and_clustering < 0 else onode.cumsum_ni_sq_di_sumv_clusters + v*onode.sum_ni_sq_di)

################

        same_parent_points = size * (edges_and_clustering < 0) \
                           + osize * (oedges_and_clustering < 0)

        # 1 / di sum per linked edge
        node.sum_reciprocals = (0 if edges_and_clustering < 0 else node.sum_reciprocals) \
                             + (0 if oedges_and_clustering < 0 else onode.sum_reciprocals) \
                             + ((1. / v) if same_parent_points != 0 else 0)

        # di sum per linked edge
        node.sum_uniqs = (0 if edges_and_clustering < 0 else node.sum_uniqs) \
                       + (0 if oedges_and_clustering < 0 else onode.sum_uniqs) \
                       + (v if (edges_and_clustering < 0 or oedges_and_clustering < 0) else 0)

        # ni^2 sum per cluster
        node.sum_ni_sq = (pow(size, 2) if edges_and_clustering < 0 else node.sum_ni_sq) \
                            + (pow(osize, 2) if oedges_and_clustering < 0 else onode.sum_ni_sq)

        # ni^2 * di sum per cluster
        node.sum_ni_sq_di = (pow(size, 2)*v if edges_and_clustering < 0 else node.sum_ni_sq_di) \
                               + (pow(osize, 2)*v if oedges_and_clustering < 0 else onode.sum_ni_sq_di)

        # (ni*di)^2 sum per cluster
        node.sum_nidi_sq = (pow(v*size, 2) if edges_and_clustering < 0 else node.sum_nidi_sq) \
                          + (pow(v*osize, 2) if oedges_and_clustering < 0 else onode.sum_nidi_sq)


        # ni * di sum per cluster
        node.sum_ni_di = (1.*size*v if edges_and_clustering < 0 else node.sum_ni_di) \
                               + (1.*osize*v if oedges_and_clustering < 0 else onode.sum_ni_di)


        return res
