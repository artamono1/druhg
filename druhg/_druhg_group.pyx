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

cdef set_precision(np.double_t prec):
    _group_PRECISION = prec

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

        old_form = node.inside_diff
        new_form = 1.*osize*border * (border*size + node.outside_diff)

        is_cluster = -edges if new_form + _group_PRECISION >= old_form else edges

        logger = logging.getLogger(__package__)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                '%.6g is_cluster %.4g %s old %.6g < new %.6g '
                'clusters %s SSS %s vs oclusters %s oSSS %s '
                'inside_diff %.6g outside_diff %.6g clusters_nidi %.6g '
                'size_path %.6g net_path %.6g',
                border,
                new_form / (old_form + _group_PRECISION),
                is_cluster < 0,
                old_form, new_form,
                edges, size, oedges, osize,
                node.inside_diff, node.outside_diff, node.clusters_nidi,
                node.size_path, node.net_path,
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

############ Every point accumulate the edge in it's path.
############ Clusterisation divides the path, cluster head measures the difference.
############ 0,d1,d2,d3, dh, d5,d6,d7, D: sum↓(d_h - d_3-0) vs sum↑(d_5-7-D - d_h)

        # ni*di sum(di - di↓) sum per cluster
        node.inside_diff =  ((v* size * ( v*( size +  node.size_path) -  node.net_path)) if  edges_and_clustering < 0 else  node.inside_diff) \
                          + ((v*osize * ( v*(osize + onode.size_path) - onode.net_path)) if oedges_and_clustering < 0 else onode.inside_diff)

        node.size_path = size+osize + node.size_path + onode.size_path
        node.net_path = v*(size+osize) + node.net_path + onode.net_path

        # ni sum(di↑ - di) sum per cluster
        node.outside_diff = (-v*size if edges_and_clustering < 0 else node.outside_diff + v*size - node.clusters_nidi) \
                          + (-v*osize if oedges_and_clustering < 0 else onode.outside_diff + v*osize - onode.clusters_nidi)

        # ni * di sum per cluster
        node.clusters_nidi = (v* size if edges_and_clustering < 0 else node.clusters_nidi) \
                           + (v*osize if oedges_and_clustering < 0 else onode.clusters_nidi)

        return res
