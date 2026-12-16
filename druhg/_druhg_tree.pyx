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

        UnionFind U
        UnionFind B

        list target_lists # cluster id -> points that target it
        list bulks # bulk id -> heap of its points' subjective values
        list borders # bulk id -> heap of its points' nearest outside neighbor

        IntIntMinHeap heap_of_sizes
        FloatIntMinHeap heap_of_unproven # bulks whose border is beyond the kNN horizon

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
        np.ndarray scan_from_arr
        np.ndarray border_from_arr
        np.double_t[:] opt_values
        np.intp_t[:] opt_endpoints
        np.intp_t[:] opt_rank
        np.intp_t[:] scan_from
        np.intp_t[:] border_from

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

        self.U = UnionFind(self.num_points, buffer_uf, buffer_fast)
        self.U.nullify()

        self.result_edges = 0
        self.heap_of_sizes = None
        self.heap_of_unproven = None
        self.target_lists = None
        self.bulks = None
        self.borders = None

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
        return self.result_values_arr, self.U.parent_arr

    cdef np.intp_t _target_heap_count(self):
        if self.heap_of_sizes is None:
            return 0
        return self.heap_of_sizes.size + self.heap_of_unproven.size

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

        parent = self.U.mark_up(i)

        rel.reciprocity = INF
        core_dis = dists[i, 0]
        for r in range(0, self.max_neighbors_search):
            j = inds[i, r]
            if parent == self.U.mark_up(j):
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

        # scan_from is the first neighbor that was outside the cluster last
        # time. Earlier neighbors are still inside; stamp them so the shared
        # count matches a walk from 0, then resume parent checks there.
        start = <int>self.scan_from[i]
        for r in range(start):
            self.ball_stamp[inds[i, r]] = self.ball_gen

        for r in range(start, <int>self.max_neighbors_search):
            # Plateau is [first eligible, rank). A streak that reaches the end
            # of the neighbor list never hits this and returns below.

            if is_equidistant and r >= rank:
                return 1

            j = inds[i, r]
            self.ball_stamp[j] = self.ball_gen
            if self.U.is_same_parent(parent, j):
                continue

            dis = dists[i, r]
            assert(dis > self.PRECISION)

            if not is_equidistant:
                self.scan_from[i] = r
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
                                np.intp_t A, np.intp_t B) except -1:
        cdef np.intp_t C

        C = self.B.union_bulks(i, j, A, B)
        self.bulks[C] = self._merge_heaps(self.bulks[A], self.bulks[B])
        self.borders[C] = self._merge_heaps(self.borders[A], self.borders[B])
        self.bulks[A] = self.bulks[B] = None
        self.borders[A] = self.borders[B] = None
        return C

    cdef void _push_size(self, np.intp_t A) except *:
        cdef FloatIntMinHeap heap = self.borders[A]
        self.heap_of_sizes.push(heap.size, A)

    cdef np.double_t _border_key(self, np.intp_t a, np.intp_t A,
                                 np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists):
        # Distance to a's nearest neighbor outside bulk A. When every kNN
        # neighbor is inside, unseen points start at the K-th distance.
        cdef np.intp_t r, K

        K = self.max_neighbors_search
        r = self.border_from[a]
        while r < K and self.B.bulk_up(inds[a, r]) == A:
            r += 1
        self.border_from[a] = r
        if r < K:
            return dists[a, r]
        return dists[a, K - 1]

    cdef np.double_t _refresh_border(self, np.intp_t A,
                                     np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists) except *:
        # Bulk A's border: no outside point is closer than it to any of A's points.
        cdef FloatIntMinHeap heap
        cdef np.intp_t a, r
        cdef np.double_t key

        heap = self.borders[A]
        while True:
            a = heap.vals[0]
            r = self.border_from[a]
            if r < self.max_neighbors_search and self.B.bulk_up(inds[a, r]) != A:
                return heap.keys[0]
            key = self._border_key(a, A, inds, dists)
            if key == heap.keys[0]:
                return key
            heap.replace_root(key, a)

    cdef void _file_point(self, np.intp_t i, Relation* rel) except *:
        # One point, one target list: the cluster of its closest outsider.
        cdef np.intp_t Q, A
        cdef PointList points
        cdef FloatIntMinHeap heap

        self._set_optimum(i, rel)
        Q = self.U.mark_up(rel.endpoint)

        points = self.target_lists[Q]
        if points is None:
            points = PointList()
            self.target_lists[Q] = points
        points.append(i)

        A = self.B.bulk_up(i)
        heap = self.bulks[A]
        if heap is None:
            heap = FloatIntMinHeap()
            self.bulks[A] = heap
        heap.push(rel.reciprocity, i)

    cdef void _reprocess_list(self, np.intp_t cluster, np.intp_t merged,
                              np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists) except *:
        # Drop the list. Points inside the merged cluster lost their outsider
        # and are scored again. Everyone else keeps the stored edge and moves
        # to the merged cluster's list; their heap entries stay valid.
        cdef PointList points, dest
        cdef np.intp_t k, p, n_ops
        cdef Relation rel

        points = self.target_lists[cluster]
        self.target_lists[cluster] = None
        if points is None or points.size == 0:
            return

        dest = self.target_lists[merged]
        n_ops = 64
        rel = Relation(0, 0, 0, 0, 0, 0)
        for k in range(points.size):
            n_ops -= 1
            if n_ops == 0:
                n_ops = 64
                self._should_stop_mst()
            p = points.vals[k]
            if self.U.mark_up(p) == merged:
                self._clear_optimum(p)
                if self._subjectally_closest(p, merged, inds, dists, &rel):
                    self._file_point(p, &rel)
                continue
            dest.append(p)

    cdef bint _refresh_heap(self, np.intp_t A,
                            np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists) except -1:
        # The top of A becomes a live edge out_i -> out_j; 0 when none is left.
        cdef FloatIntMinHeap heap
        cdef np.intp_t i, j, p, n_ops
        cdef np.double_t v
        cdef Relation rel

        heap = self.bulks[A]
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
            p = self.U.mark_up(i)
            if p == self.U.mark_up(j):
                heap.pop()
                self._clear_optimum(i)
                if self._subjectally_closest(i, p, inds, dists, &rel):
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
            np.intp_t i, j, a, p, op, P, Q, R, A, C, Bj, \
                warn, infinitesimal, edge_cases
            np.double_t v, border
            bint unproven
            FloatIntMinHeap heap

            Relation rel = Relation(0,0,0,0, 0,0)

            np.ndarray[np.double_t, ndim=2] knn_dist
            np.ndarray[np.intp_t, ndim=2] knn_indices
            np.double_t[:, ::1] dists
            np.intp_t[:, ::1] inds

        N = self.num_points
        self.opt_values_arr = np.full(N, INF)
        self.opt_endpoints_arr = np.full(N, -1, dtype=np.intp)
        self.opt_rank_arr = np.zeros(N, dtype=np.intp)
        self.scan_from_arr = np.zeros(N, dtype=np.intp)
        self.border_from_arr = np.zeros(N, dtype=np.intp)
        self.opt_values = self.opt_values_arr
        self.opt_endpoints = self.opt_endpoints_arr
        self.opt_rank = self.opt_rank_arr
        self.scan_from = self.scan_from_arr
        self.border_from = self.border_from_arr

        self.target_lists = [None] * (2 * N)
        self.bulks = [None] * (2 * N)
        self.borders = [None] * (2 * N)
        self.B = UnionFind(N, np.zeros(2 * N, dtype=np.intp))
        self.B.nullify()
        self.heap_of_sizes = IntIntMinHeap(N)
        self.heap_of_unproven = FloatIntMinHeap()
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
                p, op = self.U.mark_up(i), self.U.mark_up(j)
                self.U.union(i, rel.endpoint, p, op)
                p, op = self.B.bulk_up(i), self.B.bulk_up(j)
                if p != op:
                    self._union_bulks(i, j, p, op)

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
            if self._subjectally_closest(i, self.U.mark_up(i), inds, dists, &rel):
                self._file_point(i, &rel)

        # Pure clusters are the starting bulks.
        for a in range(N):
            A = self.B.bulk_up(a)
            heap = self.borders[A]
            if heap is None:
                heap = FloatIntMinHeap()
                self.borders[A] = heap
            heap.push(self._border_key(a, A, inds, dists), a)

        for A in range(self.B.next_label):
            heap = self.borders[A]
            if heap is not None and self.B.parent[A] == 0:
                self.heap_of_sizes.append_unsorted(heap.size, A)
        self.heap_of_sizes.heapify()
        self.log.info(f'MSTree: {self.heap_of_sizes.size} bulks, {self.result_edges:.0f} pure edges {100.*self.result_edges/self.num_points:.2f}%. Continue with branch connections.')

#### Main loop.
#### Drain the smallest bulk while its best value is below its border.
        while self.result_edges < self.num_points - 1 :
            self._should_stop_mst()

            if self.heap_of_sizes.size != 0:
                A = self.heap_of_sizes.vals[0]
                self.heap_of_sizes.pop()
                unproven = 0
            elif self.heap_of_unproven.size != 0:
                A = self.heap_of_unproven.vals[0]
                self.heap_of_unproven.pop()
                unproven = 1
            else:
                break
            if self.B.parent[A] != 0:
                continue

            while self.result_edges < self.num_points - 1:
                if not self._refresh_heap(A, inds, dists):
                    break
                i, j = self.out_i, self.out_j
                v = self.opt_values[i]
                Bj = self.B.bulk_up(j)

                if unproven and Bj == A:
                    if self.heap_of_unproven.size != 0 and v > self.heap_of_unproven.keys[0]:
                        self.heap_of_unproven.push(v, A)
                        break
                else:
                    border = self._refresh_border(A, inds, dists)
                    if v + self.PRECISION >= border:
                        heap = self.borders[A]
                        a = heap.vals[0]
                        if self.border_from[a] < self.max_neighbors_search:
                            p = inds[a, self.border_from[a]]
                            C = self._union_bulks(a, p, A, self.B.bulk_up(p))
                        elif Bj != A:
                            C = self._union_bulks(i, j, A, Bj)
                        else:
                            self.heap_of_unproven.push(v, A)
                            break
                        self._push_size(C)
                        break

                heap = self.bulks[A]
                heap.pop()
                P, Q = self.U.mark_up(i), self.U.mark_up(j)
                self.result_write(v, i, j, self.opt_rank[i])
                R = self.U.union(i, j, P, Q)
                # Both reprocessed lists append outsiders onto this one buffer.
                self.target_lists[R] = PointList()
                self._reprocess_list(P, R, inds, dists)
                self._reprocess_list(Q, R, inds, dists)
                if unproven:
                    self._push_size(A)
                    break

        return edge_cases
