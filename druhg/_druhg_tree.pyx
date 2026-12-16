# cython: language_level=3
# cython: boundscheck=False
# cython: nonecheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# cython: cdivision=True

# Builds minimum spanning tree for druhg algorithm
# uses dialectics to evaluate reciprocity
# drains the smallest bulks first while their best edge stays below the
# nearest outside neighbor of any of their points
# Author: Pavel Artamonov
# License: 3-clause BSD


import numpy as np
cimport numpy as np
import sys
import time


from ._druhg_tree_logging import TreeLogging

cdef extern from "Python.h":
    int PyErr_CheckSignals() except -1

from ._druhg_unionfind import UnionFind
from ._druhg_unionfind cimport UnionFind
from ._druhg_pairwise import PairwiseDistanceTreeSparse, PairwiseDistanceTreeGeneric
from ._druhg_tree_heap import FloatIntMinHeap, IntIntMinHeap, PointList
from ._druhg_tree_heap cimport FloatIntMinHeap, IntIntMinHeap, PointList

cdef np.double_t INF = sys.float_info.max

def allocate_buffer_values(np.intp_t num_points):
    return np.empty((num_points - 1), dtype=np.double)
def allocate_buffer_edgepairs(np.intp_t num_points):
    return np.empty((num_points*2 - 2), dtype=np.intp)
def allocate_buffer_ranks(np.intp_t num_points):
    return np.empty((num_points - 1), dtype=np.intp)


cdef class UniversalReciprocity (object):
    """Constructs DRUHG spanning tree and marks parents of clusters

    Parameters
    ----------

    algorithm : int
        0/1 - for KDTree/BallTree object
        2/3 - for a full/scipy.sparse precomputed pairwise squared distance matrix

    data: object
        Pass KDTree/BallTree objects or pairwise matrix.

    max_neighbors_search : int, optional (default= 16)
        The max_neighbors_search parameter of DRUHG.
        Effects performance vs precision.
        Default is more than enough.

    metric : string, optional (default='euclidean')
        The metric used to compute distances for the tree.
        Used only with KDTree/BallTree option.

    leaf_size : int, optional (default=20)
        Leaf size of the injected KDTree/BallTree. Kept for API compatibility.

    n_jobs : int, optional (default=4)
        Parallel jobs for NeighborTree kNN queries. ``1`` forces sequential
        Numba kernels; larger values cap Numba's thread count. Ignored for
        precomputed pairwise distance trees.

    **kwargs :
        Keyword args passed to the metric.
        Used only with KDTree/BallTree option.
    """

    cdef:
        object tree
        object dist_tree

        np.double_t PRECISION

        np.intp_t num_points
        np.intp_t num_features

        np.intp_t max_neighbors_search

        np.intp_t n_jobs

        UnionFind cluster_uf
        UnionFind bulk_uf

        list cluster_target_lists # cluster id -> points that target it
        list bulk_values # bulk id -> heap of its points' subjective values
        list bulk_borders # bulk id -> heap of its points' nearest outside neighbor

        IntIntMinHeap bulk_sizes_heap
        FloatIntMinHeap bulk_unproven_heap # bulks whose border is beyond the kNN horizon

        np.ndarray ball_stamp_arr
        np.uint32_t[::1] ball_stamp
        np.uint32_t ball_gen

        np.intp_t result_edges
        np.ndarray result_values_arr
        np.ndarray result_pairs_arr
        np.ndarray result_rank_arr
        bint logger_debug
        object logger
        object log

        np.double_t t0
        np.double_t progress_interval
        np.double_t t_last_progress
        bint interrupted
        object interrupt_reason

        np.ndarray opt_values_arr
        np.ndarray opt_endpoints_arr
        np.ndarray opt_rank_arr
        np.ndarray cluster_scan_from_arr
        np.ndarray bulk_border_arr
        np.ndarray bulk_border_point_arr
        np.ndarray bulk_size_arr
        np.double_t[:] opt_values
        np.intp_t[:] opt_endpoints
        np.intp_t[:] opt_rank
        np.intp_t[:] cluster_scan_from
        np.double_t[:] bulk_border # 0 when every kNN neighbor is inside the bulk
        np.intp_t[:] bulk_border_point # outside point that set bulk_border
        np.intp_t[:] bulk_size

        np.intp_t out_i
        np.intp_t out_j

    def __init__(self, algorithm, tree,
                 buffer_uf, buffer_fast, buffer_values,
                 max_neighbors_search=16, metric='euclidean', leaf_size=20, n_jobs=4,
                 buffer_ranks=None, buffer_edgepairs=None,
                 progress_interval=None,
                 **kwargs):

        self.log = TreeLogging()
        self.logger = self.log.logger
        self.logger_debug = self.log.debug_enabled

        self.PRECISION = kwargs.get('double_precision', 0.0000001)  # relevant if distances are tiny
        self.n_jobs = n_jobs

        if algorithm == 0 or algorithm == 1:
            self.dist_tree = tree
            self.tree = tree
            self.num_points = self.tree.data.shape[0]
        elif algorithm == 2:
            self.dist_tree = PairwiseDistanceTreeGeneric(tree.shape[0], tree)
            self.tree = tree
            self.num_points = self.tree.shape[0]
        elif algorithm == 3:
            self.dist_tree = PairwiseDistanceTreeSparse(tree.shape[0], tree)
            self.tree = tree
            self.num_points = self.tree.shape[0]
        else:
            raise ValueError('algorithm value '+str(algorithm)+' is not valid')

        # Generation-stamped membership: stamp[j] == ball_gen means j is in the ball.
        # Avoids Python set hash traffic on every reciprocity evaluation.
        self.ball_stamp_arr = np.zeros(self.num_points, dtype=np.uint32)
        self.ball_stamp = self.ball_stamp_arr
        self.ball_gen = 0

        self.max_neighbors_search = max_neighbors_search

        self.progress_interval = 0.
        if progress_interval is not None:
            p = float(progress_interval)
            if p > 0.:
                self.progress_interval = p
        self.interrupted = 0
        self.interrupt_reason = None
        self.t0 = 0.
        self.t_last_progress = 0.

        self.cluster_uf = UnionFind(self.num_points, buffer_uf, buffer_fast)
        self.cluster_uf.nullify()

        self.result_edges = 0
        self.bulk_sizes_heap = None
        self.bulk_unproven_heap = None
        self.cluster_target_lists = None
        self.bulk_values = None
        self.bulk_borders = None

        self.result_values_arr = buffer_values
        if len(self.result_values_arr) < self.num_points - 1:
            self.logger.error('ERROR: values buffer is too small '+str(len(self.result_values_arr))+' '+str(self.num_points - 1))
            return

        self.result_pairs_arr = buffer_edgepairs # np.empty((self.num_points*2 - 2))
        if self.result_pairs_arr is not None and len(self.result_pairs_arr) < self.num_points*2 - 2:
            self.logger.error('ERROR: edgepairs buffer is too small '+str(len(self.result_pairs_arr))+' '+str(self.num_points*2 - 2))
            return

        self.result_rank_arr = buffer_ranks # np.empty((self.num_points - 1))
        if self.result_rank_arr is not None and len(self.result_rank_arr) < self.num_points - 1:
            self.logger.error('ERROR: ranks buffer is too small '+str(len(self.result_rank_arr))+' '+str(self.num_points - 1))
            return

        self._compute_tree_edges()

    cpdef tuple get_tree(self):
        return self.result_values_arr[:self.result_edges * 2], self.result_pairs_arr[:self.result_edges*2].astype(int)

    cpdef np.intp_t get_num_edges(self): # Small k-nn can result in missing edges
        return self.result_edges

    cpdef object get_interrupt_reason(self):
        return self.interrupt_reason

    cpdef tuple get_buffers(self):
        return self.result_values_arr, self.cluster_uf.parent_arr

    cdef np.intp_t _target_heap_count(self):
        if self.bulk_sizes_heap is None:
            return 0
        return self.bulk_sizes_heap.size + self.bulk_unproven_heap.size

    cdef void _note_interrupt(self, reason) except *:
        if self.interrupted or self.result_edges >= self.num_points - 1:
            return
        self.interrupted = 1
        self.interrupt_reason = reason
        self.log.note_interrupt(reason, self._target_heap_count() + 1, self.result_edges, self.num_points)

    cdef void _prompt_progress(self) except *:
        self.log.prompt_progress(
            self._target_heap_count() + 1, self.result_edges, self.num_points, time.monotonic() - self.t0)
        self.t_last_progress = time.monotonic()

    cdef void _should_stop_mst(self) except *:
        if (self.result_edges < self.num_points - 1
                and self.progress_interval > 0.
                and (time.monotonic() - self.t_last_progress) >= self.progress_interval):
            self._prompt_progress()
        PyErr_CheckSignals()

    cdef void _finalize_incomplete_tree(self):
        if self.result_edges >= self.num_points - 1:
            return
        if self.result_pairs_arr is not None:
            self.result_pairs_arr[2 * self.result_edges] = -1
            self.result_pairs_arr[2 * self.result_edges + 1] = -1
        self.result_values_arr[self.result_edges] = -1

    cdef void _finish_mst(self, np.intp_t edge_cases) except *:
        self.log.finish_mst(
            self.interrupted, self.interrupt_reason,
            self._target_heap_count(),
            self.result_edges, self.num_points,
            edge_cases, self.max_neighbors_search,
            time.monotonic() - self.t0)
        if self.result_edges != self.num_points - 1:
            self._finalize_incomplete_tree()

    cdef void result_write(self, np.double_t v, np.intp_t a, np.intp_t b, np.double_t r):
        cdef np.intp_t i

        i = self.result_edges
        self.result_edges += 1
        self.result_values_arr[i] = v

        if self.result_pairs_arr is not None:
            self.result_pairs_arr[2 * i] = a
            self.result_pairs_arr[2 * i + 1] = b
        if self.result_rank_arr is not None:
            self.result_rank_arr[i] = r

        if self.logger_debug:
            self.logger.debug('+Edge %s %s value %s rank %s', a,b, v, r)


    cdef bint _pure_reciprocity(self, np.intp_t i,
                                np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists,
                                Relation* rel, np.intp_t* infinitesimal):
        cdef:
            np.intp_t r, j, \
                parent, \
                rank

            np.double_t dis, core_dis, odis

        parent = self.cluster_uf.mark_up(i)

        rel.reciprocity = INF
        core_dis = dists[i, 0]
        for r in range(0, self.max_neighbors_search):
            j = inds[i, r]
            if parent == self.cluster_uf.mark_up(j):
                continue

            dis = dists[i, r]
            if dis > core_dis + self.PRECISION:
                break

            if dis == 0.: # degenerate case.
                rel.reciprocity = 0.
                rel.endpoint = j
                rank = 0
                while rank < self.max_neighbors_search and dists[i, rank] <= self.PRECISION:
                    rank += 1
                rel.max_rank = rank + 1
                return 1
            infinitesimal += dis <= self.PRECISION

            if dists[j, 0] + self.PRECISION < dis:
                return 0

            rank = r + 1
            while rank < self.max_neighbors_search and dists[i, rank] <= dis + self.PRECISION:
                rank += 1

            odis = dists[j, rank - 1]
            if odis >= dis + self.PRECISION:
                continue
            if odis + self.PRECISION <= dis :
                continue
            if rank < self.max_neighbors_search and dists[j, rank] < dis + self.PRECISION:
                continue

            rel.reciprocity = dis
            rel.endpoint = j
            rel.max_rank = rank + 1
            return 1
        return 0

    cdef bint _subjectally_closest(self, np.intp_t i, np.intp_t parent,
                                    np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists,
                                    Relation* rel):
        cdef:
            int rank, orank, r, inter, is_equidistant, start
            np.intp_t j

            np.double_t v, dis, equidistance
        rel.reciprocity = INF

        is_equidistant = 0
        equidistance = 0
        rank = 0

        self.ball_gen += 1
        if self.ball_gen == 0:
            # uint32 wrap: generation 0 collides with the zeroed array, so reset.
            self.ball_stamp_arr.fill(0)
            self.ball_gen = 1
        self.ball_stamp[i] = self.ball_gen

        # cluster_scan_from is the first neighbor that was outside the cluster last
        # time. Earlier neighbors are still inside; stamp them so the shared
        # count matches a walk from 0, then resume parent checks there.
        start = <int>self.cluster_scan_from[i]
        for r in range(start):
            self.ball_stamp[inds[i, r]] = self.ball_gen

        for r in range(start, <int>self.max_neighbors_search):
            # Plateau is [first eligible, rank). A streak that reaches the end
            # of the neighbor list never hits this and returns below.

            if is_equidistant and r >= rank:
                return 1

            j = inds[i, r]
            self.ball_stamp[j] = self.ball_gen
            if self.cluster_uf.is_same_parent(parent, j):
                continue

            dis = dists[i, r]
            assert(dis > self.PRECISION)

            if not is_equidistant:
                self.cluster_scan_from[i] = r
                rank = r + 1
                while rank < self.max_neighbors_search and dists[i, rank] <= dis + self.PRECISION:
                    self.ball_stamp[inds[i, rank]] = self.ball_gen
                    rank += 1
                if rank > r + 1:
                    equidistance = dis

            orank = 0
            inter = 0
            while orank < self.max_neighbors_search and dists[j, orank] <= dis + self.PRECISION:
                inter += inds[j, orank] != i and self.ball_stamp[inds[j, orank]] == self.ball_gen
                orank += 1

            v = max(dists[i, orank - 1] + self.PRECISION,  dis * rank / (orank - inter)) # со своей стороны r<=oR

            assert(v!=0)
            assert(v+self.PRECISION>dis)

            if self.logger_debug:
                self.logger.debug('%s-%s closest %s', i, j, v)
                self.logger.debug('  r %s, %s (%s) d %s (%s, %s)', rank+1, orank+1, inter, dis, dists[i, orank], dists[j, rank])

            if equidistance == 0:
                rel.endpoint = j
                rel.max_rank = orank
                rel.reciprocity = v
                return 1
            if not is_equidistant or v < rel.reciprocity:
                is_equidistant = 1
                rel.endpoint = j
                rel.max_rank = orank
                rel.reciprocity = v
        return is_equidistant

    cdef void _clear_optimum(self, np.intp_t i):
        self.opt_values[i] = INF
        self.opt_endpoints[i] = -1
        self.opt_rank[i] = 0

    cdef void _set_optimum(self, np.intp_t i, Relation* rel) except *:
        self.opt_values[i] = rel.reciprocity
        self.opt_endpoints[i] = rel.endpoint
        self.opt_rank[i] = <np.intp_t> rel.max_rank

    cdef FloatIntMinHeap _merge_heaps(self, FloatIntMinHeap ha, FloatIntMinHeap hb):
        # Larger heap survives; the smaller one is pushed into it.
        if ha is None:
            return hb
        if hb is None:
            return ha
        if ha.size < hb.size:
            hb.extend_from(ha)
            return hb
        ha.extend_from(hb)
        return ha

    cdef np.intp_t _union_bulks(self, np.intp_t i, np.intp_t j,
                                np.intp_t bulk_i, np.intp_t bulk_j) except -1:
        cdef np.intp_t merged_bulk

        merged_bulk = self.bulk_uf.union_bulks(i, j, bulk_i, bulk_j)
        self.bulk_values[merged_bulk] = self._merge_heaps(self.bulk_values[bulk_i], self.bulk_values[bulk_j])
        self.bulk_borders[merged_bulk] = self._merge_heaps(self.bulk_borders[bulk_i], self.bulk_borders[bulk_j])
        self.bulk_values[bulk_i] = self.bulk_values[bulk_j] = None
        self.bulk_borders[bulk_i] = self.bulk_borders[bulk_j] = None
        self.bulk_size[merged_bulk] = self.bulk_size[bulk_i] + self.bulk_size[bulk_j]
        return merged_bulk

    cdef void _push_bulk_size(self, np.intp_t bulk) except *:
        self.bulk_sizes_heap.push(self.bulk_size[bulk], bulk)

    cdef void _scan_bulk_border(self, np.intp_t a, np.intp_t bulk,
                           np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists):
        # a's nearest kNN neighbor outside the bulk. Neighbors before
        # cluster_scan_from share a's cluster and so its bulk. 0 when every neighbor is inside.
        cdef np.intp_t r, j

        for r in range(self.cluster_scan_from[a], self.max_neighbors_search):
            j = inds[a, r]
            if self.bulk_uf.bulk_up(j) != bulk:
                self.bulk_border[a] = dists[a, r]
                self.bulk_border_point[a] = j
                return
        self.bulk_border[a] = 0.
        self.bulk_border_point[a] = -1

    cdef void _note_bulk_border(self, np.intp_t j, np.double_t d, np.intp_t a) except *:
        # a lies within d of j, outside j's bulk. 0 never rises.
        cdef FloatIntMinHeap heap

        if d >= self.bulk_border[j]:
            return
        self.bulk_border[j] = d
        self.bulk_border_point[j] = a
        heap = self.bulk_borders[self.bulk_uf.bulk_up(j)]
        heap.push(d, j)

    cdef bint _bulk_border_fits(self, np.intp_t bulk, np.double_t v,
                           np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists) except -1:
        # Whether v stays below the bulk's border. Keys never exceed the border
        # they stand for, so a v below the top key needs no validation. When
        # it is not below, the top is validated and on 0 it is the blocker.
        # An entry is live while its key equals bulk_border of its point.
        cdef FloatIntMinHeap heap
        cdef np.intp_t a
        cdef np.double_t key

        heap = self.bulk_borders[bulk]
        while True:
            key = heap.keys[0]
            if v + self.PRECISION < key:
                return 1
            a = heap.vals[0]
            if key != self.bulk_border[a]:
                heap.pop()
                continue
            if key == 0. or self.bulk_uf.bulk_up(self.bulk_border_point[a]) != bulk:
                return 0
            self._scan_bulk_border(a, bulk, inds, dists)
            if self.bulk_border[a] > 0.:
                self._note_bulk_border(self.bulk_border_point[a], self.bulk_border[a], a)
            heap.replace_root(self.bulk_border[a], a)

    cdef void _file_point(self, np.intp_t i, Relation* rel) except *:
        # One point, one target list: the cluster of its closest outsider.
        cdef np.intp_t target_cluster, bulk
        cdef PointList points
        cdef FloatIntMinHeap heap

        self._set_optimum(i, rel)
        target_cluster = self.cluster_uf.mark_up(rel.endpoint)

        points = self.cluster_target_lists[target_cluster]
        if points is None:
            points = PointList()
            self.cluster_target_lists[target_cluster] = points
        points.append(i)

        bulk = self.bulk_uf.bulk_up(i)
        heap = self.bulk_values[bulk]
        if heap is None:
            heap = FloatIntMinHeap()
            self.bulk_values[bulk] = heap
        heap.push(rel.reciprocity, i)

    cdef void _reprocess_cluster_list(self, np.intp_t cluster, np.intp_t merged,
                              np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists) except *:
        # Drop the list. Points inside the merged cluster lost their outsider
        # and are scored again. Everyone else keeps the stored edge and moves
        # to the merged cluster's list; their heap entries stay valid.
        cdef PointList points, dest
        cdef np.intp_t k, p, n_ops
        cdef Relation rel

        points = self.cluster_target_lists[cluster]
        self.cluster_target_lists[cluster] = None
        if points is None or points.size == 0:
            return

        dest = self.cluster_target_lists[merged]
        n_ops = 64
        rel = Relation(0, 0, 0, 0, 0, 0)
        for k in range(points.size):
            n_ops -= 1
            if n_ops == 0:
                n_ops = 64
                self._should_stop_mst()
            p = points.vals[k]
            if self.cluster_uf.mark_up(p) == merged:
                self._clear_optimum(p)
                if self._subjectally_closest(p, merged, inds, dists, &rel):
                    self._file_point(p, &rel)
                continue
            dest.append(p)

    cdef bint _refresh_bulk_values(self, np.intp_t bulk,
                            np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists) except -1:
        # The top of A becomes a live edge out_i -> out_j; 0 when none is left.
        cdef FloatIntMinHeap heap
        cdef np.intp_t i, j, cluster_i, n_ops
        cdef np.double_t v
        cdef Relation rel

        heap = self.bulk_values[bulk]
        if heap is None:
            return 0
        n_ops = 64
        rel = Relation(0, 0, 0, 0, 0, 0)
        while heap.size:
            n_ops -= 1
            if n_ops == 0:
                n_ops = 64
                self._should_stop_mst()

            v = heap.keys[0]
            i = heap.vals[0]
            j = self.opt_endpoints[i]
            if j < 0 or self.opt_values[i] != v:
                heap.pop()
                continue
            cluster_i = self.cluster_uf.mark_up(i)
            if cluster_i == self.cluster_uf.mark_up(j):
                heap.pop()
                self._clear_optimum(i)
                if self._subjectally_closest(i, cluster_i, inds, dists, &rel):
                    self._file_point(i, &rel)
                continue
            self.out_i = i
            self.out_j = j
            return 1
        return 0

    cdef void _compute_tree_edges(self) except *:
        cdef np.intp_t edge_cases

        edge_cases = 0
        self.t0 = time.monotonic()
        self.t_last_progress = self.t0
        try:
            edge_cases = self._form_mst()
        except KeyboardInterrupt:
            self._note_interrupt('KeyboardInterrupt')
        try:
            self._finish_mst(edge_cases)
        except KeyboardInterrupt:
            self._note_interrupt('KeyboardInterrupt')

    cdef np.intp_t _form_mst(self) except -1:
        # DRUHG
        # Pure reciprocal edges are committed first; their clusters are the
        # starting bulks.
        #
        # Each point has one candidate: its subjectally closest outsider.
        # First non-cluster neighbor with value above raw distance.
        #
        # Isolated bulks connect their inner clusters:
        # - heap of point's subjectally values used to determine the edge
        # - heap of point's closest bulks used to guarantee isolation
        # - heaps grow lazily forward, bulks slowly merge into one
        #
        # The smallest bulk by point's count is processed. A merge
        # rescores only the points whose target was absorbed. A blocked bulk
        # joins the bulk of its blocking neighbor and is requeued by its new
        # size. When the block is the kNN horizon and the target is inside,
        # the bulk is parked; parked bulks commit one edge each in value
        # order once no safe work is left. This step is not proven.
        #
        cdef:
            np.intp_t i, j, a, blocker, cluster_i, cluster_j, merged_cluster, \
                bulk, bulk_i, bulk_j, merged_bulk, \
                warn, infinitesimal, edge_cases, n_unproven = 0
            np.double_t v
            bint unproven
            FloatIntMinHeap heap

            Relation rel = Relation(0,0,0,0, 0,0)

            np.ndarray[np.double_t, ndim=2] knn_dist
            np.ndarray[np.intp_t, ndim=2] knn_indices
            np.double_t[:, ::1] dists
            np.intp_t[:, ::1] inds
            np.intp_t[:] own_bulk_border_point
            np.double_t[:] own_bulk_border

        N = self.num_points
        self.opt_values_arr = np.full(N, INF)
        self.opt_endpoints_arr = np.full(N, -1, dtype=np.intp)
        self.opt_rank_arr = np.zeros(N, dtype=np.intp)
        self.cluster_scan_from_arr = np.zeros(N, dtype=np.intp)
        self.bulk_border_arr = np.zeros(N)
        self.bulk_border_point_arr = np.full(N, -1, dtype=np.intp)
        self.bulk_size_arr = np.zeros(2 * N, dtype=np.intp)
        self.bulk_size_arr[:N] = 1
        self.opt_values = self.opt_values_arr
        self.opt_endpoints = self.opt_endpoints_arr
        self.opt_rank = self.opt_rank_arr
        self.cluster_scan_from = self.cluster_scan_from_arr
        self.bulk_border = self.bulk_border_arr
        self.bulk_border_point = self.bulk_border_point_arr
        self.bulk_size = self.bulk_size_arr

        self.cluster_target_lists = [None] * (2 * N)
        self.bulk_values = [None] * (2 * N)
        self.bulk_borders = [None] * (2 * N)
        self.bulk_uf = UnionFind(N, np.zeros(2 * N, dtype=np.intp))
        self.bulk_uf.nullify()
        self.bulk_sizes_heap = IntIntMinHeap(N)
        self.bulk_unproven_heap = FloatIntMinHeap()
        self.out_i = -1
        self.out_j = -1

        edge_cases = 0
        self.log.knn_query_start(
            self.max_neighbors_search, self.num_points,
            self.progress_interval > 0.)
        knn_dist, knn_indices = self.dist_tree.query(
                    self.tree.data,
                    k=self.max_neighbors_search,
                    dualtree=True,
                    breadth_first=True,
                    n_jobs=self.n_jobs,
                    )
        self.log.knn_query_done()
        self._should_stop_mst()
        knn_dist = np.ascontiguousarray(knn_dist)
        knn_indices = np.ascontiguousarray(knn_indices)
        dists = knn_dist
        inds = knn_indices

#### Initialization and pure reciprocity (ranks equal)
        self.log.info(f'MSTree: initializing nearest connections. Pure autoconnect.')
        warn, infinitesimal = 0, 0

        i = self.num_points
        while i:
            self._should_stop_mst()
            i -= 1
            if dists[i, 0] < 0.:
                self.log.error('Distances cannot be negative! Exiting. '+str(i)+' '+str(dists[i, 0]))
                return edge_cases
            if self._pure_reciprocity(i, inds, dists, &rel, &infinitesimal):
                j = rel.endpoint
                self.result_write(rel.reciprocity, i, j, rel.max_rank - 1)
                cluster_i, cluster_j = self.cluster_uf.mark_up(i), self.cluster_uf.mark_up(j)
                self.cluster_uf.union(i, rel.endpoint, cluster_i, cluster_j)
                bulk_i, bulk_j = self.bulk_uf.bulk_up(i), self.bulk_uf.bulk_up(j)
                if bulk_i != bulk_j:
                    self._union_bulks(i, j, bulk_i, bulk_j)

                if rel.reciprocity == 0.: # values match
                    warn += 1
                    i += 1  # need to relaunch same index
                    continue
                if rel.max_rank > 2:
                    i += 1  # need to relaunch same index
                    continue

        if self.result_edges >= self.num_points - 1:
            self.log.info('Two subjects only')
            return edge_cases
        if warn > 0:
            self.log.info(
            'A lot of values('+str(warn)+') are the same. Try increasing max_neighbors_search('+str(self.max_neighbors_search)+
            ') parameter.')
        if infinitesimal > 0:
            self.log.warning('Some distances('+str(infinitesimal)+') are smaller than self.PRECISION ('+str(self.PRECISION)+
                   ') level. Try decreasing double_precision parameter.')

        # Pure unions are finished, so target cluster ids stay live until a merge.
        i = self.num_points
        while i:
            self._should_stop_mst()
            i -= 1
            if self._subjectally_closest(i, self.cluster_uf.mark_up(i), inds, dists, &rel):
                self._file_point(i, &rel)

        # Pure clusters are the starting bulks.
        for a in range(N):
            bulk = self.bulk_uf.bulk_up(a)
            heap = self.bulk_borders[bulk]
            if heap is None:
                heap = FloatIntMinHeap()
                self.bulk_borders[bulk] = heap
            self._scan_bulk_border(a, bulk, inds, dists)
            heap.push(self.bulk_border[a], a)
        own_bulk_border_point = self.bulk_border_point_arr.copy()
        own_bulk_border = self.bulk_border_arr.copy()
        for a in range(N):
            if own_bulk_border_point[a] >= 0:
                self._note_bulk_border(own_bulk_border_point[a], own_bulk_border[a], a)

        for bulk in range(self.bulk_uf.next_label):
            if self.bulk_borders[bulk] is not None and self.bulk_uf.parent[bulk] == 0:
                self.bulk_sizes_heap.append_unsorted(self.bulk_size[bulk], bulk)
        self.bulk_sizes_heap.heapify()
        self.log.info(f'MSTree: {self.bulk_sizes_heap.size} bulks, {self.result_edges:.0f} pure edges {100.*self.result_edges/self.num_points:.2f}%. Continue with branch connections.')

#### Main loop.
#### Drain the smallest bulk while its best value is below its border.
        while self.result_edges < self.num_points - 1 :
            self._should_stop_mst()

            if self.bulk_sizes_heap.size != 0:
                bulk = self.bulk_sizes_heap.vals[0]
                self.bulk_sizes_heap.pop()
                unproven = 0
            elif self.bulk_unproven_heap.size != 0:
                bulk = self.bulk_unproven_heap.vals[0]
                self.bulk_unproven_heap.pop()
                unproven = 1
            else:
                break
            if self.bulk_uf.parent[bulk] != 0:
                continue

            while self.result_edges < self.num_points - 1:
                if not self._refresh_bulk_values(bulk, inds, dists):
                    break
                i, j = self.out_i, self.out_j
                v = self.opt_values[i]
                bulk_j = self.bulk_uf.bulk_up(j)

                if unproven and bulk_j == bulk:
                    if self.bulk_unproven_heap.size != 0 and v > self.bulk_unproven_heap.keys[0]:
                        self.bulk_unproven_heap.push(v, bulk)
                        break
                else:
                    if not self._bulk_border_fits(bulk, v, inds, dists):
                        heap = self.bulk_borders[bulk]
                        a = heap.vals[0]
                        if self.bulk_border[a] > 0.:
                            blocker = self.bulk_border_point[a]
                            merged_bulk = self._union_bulks(a, blocker, bulk, self.bulk_uf.bulk_up(blocker))
                        elif bulk_j != bulk:
                            merged_bulk = self._union_bulks(i, j, bulk, bulk_j)
                        else:
                            self.bulk_unproven_heap.push(v, bulk)
                            break
                        self._push_bulk_size(merged_bulk)
                        break

                heap = self.bulk_values[bulk]
                heap.pop()
                cluster_i, cluster_j = self.cluster_uf.mark_up(i), self.cluster_uf.mark_up(j)
                self.result_write(v, i, j, self.opt_rank[i])
                merged_cluster = self.cluster_uf.union(i, j, cluster_i, cluster_j)
                # Both reprocessed lists append outsiders onto this one buffer.
                self.cluster_target_lists[merged_cluster] = PointList()
                self._reprocess_cluster_list(cluster_i, merged_cluster, inds, dists)
                self._reprocess_cluster_list(cluster_j, merged_cluster, inds, dists)
                if unproven:
                    n_unproven += 1
                    self._push_bulk_size(bulk)
                    break

        self.log.info(f'MSTree: {n_unproven} edges committed without a proven border.')
        return edge_cases
