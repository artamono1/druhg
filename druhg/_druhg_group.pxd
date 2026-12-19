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

cdef set_precision(np.double_t prec)

cdef struct GroupNode:
    np.double_t sum_reciprocals  # 1 / di sum per linked
    np.double_t sum_reciprocals2 # 1 / di sum per clusterized
    np.double_t sum_uniqs # di sum per linked
    np.double_t cum_clustering # H - h per linked
    np.intp_t area_height  #
    np.intp_t cluster_height  #
    np.double_t sum_weighted_reciprocals  # ni / di Ni sum per linked
    np.double_t sum_weighted_connections  # ni di / Ni sum per linked
    np.double_t sum_product_reciprocals   # ni Ni / di sum per linked
    np.double_t sum_weighted_reciprocal_area_dis # n_i / d_i A_i sum per linked
    np.double_t sum_weighted_reciprocal_area # n_i / A_i sum per linked
    np.double_t sum_weighted_height_dis # L1 * D sum (n_i / d_i * h_i) >= N_1 * L
    np.double_t sum_weighted_height # L1 * sum (n_i / h_i) >= N_1 * L
    np.double_t sum_ni_sq # ni^2 sum per cluster
    np.double_t sum_ni_sq_di # ni^2 * di sum per cluster
    np.double_t sum_ni_di # ni * di sum per cluster

cdef class Group:
    cdef:
        np.intp_t _size
        np.intp_t _neg_uniq_edges  # negative means it didn't cluster
        np.intp_t points(self)
        np.intp_t uniq_edges(self)  # returns absolute of _neg_uniq_edges

    @staticmethod
    cdef np.intp_t will_cluster(np.intp_t size, np.intp_t edges, GroupNode* node,
                                 np.double_t border,
                                 np.intp_t osize, np.intp_t oedges, GroupNode* onode)

    @staticmethod
    cdef np.intp_t aggregate(np.intp_t size, np.intp_t edges, GroupNode* node,
                              np.double_t v,
                              np.intp_t osize, np.intp_t oedges, GroupNode* onode)
