# cython: language_level=3
# cython: boundscheck=False
# cython: nonecheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# cython: cdivision=True

# Builds minimum spanning tree for druhg algorithm
# uses dialectics to evaluate reciprocity
# files each point's closest outsider on its target's list, and merges
# the best of those lists. Bulks (closed groups of targeting clusters) grow
# smallest first, committing only edges the global order would commit too.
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

cdef enum:
    BULK_IDLE = 0
    BULK_ACTIVE = 1
    BULK_BLOCKED = 2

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

        list target_lists # cluster id -> points that target it

        np.ndarray best_values_arr
        np.ndarray best_points_arr
        np.double_t[:] best_values
        np.intp_t[:] best_points

        # Bulk: union of clusters closed under targeting. No point targets
        # across a bulk border, so bulks evolve independently below their
        # border distances.
        UnionFind B
        bint bulks_ready
        bint local_commits
        list bulk_edges # bulk id -> lazy heap of (v, i), i the best of a list
        list bulk_borders # bulk id -> lazy heap of (distance to outside, x)
        np.ndarray bulk_size_arr
        np.ndarray bulk_border_arr
        np.ndarray bulk_state_arr
        np.ndarray border_scan_arr
        np.intp_t[:] bulk_size
        np.double_t[:] bulk_border
        np.intp_t[:] bulk_state
        np.intp_t[:] border_scan
        IntIntMinHeap active_bulks # (size, bulk)
        FloatIntMinHeap blocked_bulks # (v, i) of the bulk's best edge
        FloatIntMinHeap border_heap # (border, bulk)
        PointList new_bulks
        np.double_t border_floor
        np.intp_t local_edges
        np.intp_t global_edges

        np.double_t[:, ::1] dists
        np.intp_t[:, ::1] inds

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
        np.double_t[:] opt_values
        np.intp_t[:] opt_endpoints
        np.intp_t[:] opt_rank
        np.intp_t[:] scan_from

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
        self.local_commits = bool(kwargs.get('bulk_local_commits', True))  # False: plain global order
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
        self.active_bulks = None
        self.blocked_bulks = None
        self.target_lists = None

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
        if self.active_bulks is None:
            return 0
        return self.active_bulks.size + self.blocked_bulks.size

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

    cdef void _note_best(self, np.intp_t Q, np.double_t v, np.intp_t i) except *:
        # Ties go to the smaller point id so the order never depends on cluster labels.
        # Bulk heaps are lazy: an entry (v, i) is live while i is still its list's best.
        cdef np.intp_t b

        b = self.best_points[Q]
        if b >= 0 and (v > self.best_values[Q] or (v == self.best_values[Q] and i >= b)):
            return
        self.best_values[Q] = v
        self.best_points[Q] = i
        if self.bulks_ready:
            (<FloatIntMinHeap> self.bulk_edges[self.B.bulk_up(i)]).push(v, i)

    cdef void _file_point(self, np.intp_t i, Relation* rel) except *:
        # One point, one target list: the cluster of its closest outsider.
        cdef np.intp_t Q, a, b
        cdef PointList points

        self._set_optimum(i, rel)
        Q = self.U.mark_up(rel.endpoint)
        a = self.B.bulk_up(i)
        b = self.B.bulk_up(rel.endpoint)
        if a != b:
            self._join_bulks(a, b)

        points = self.target_lists[Q]
        if points is None:
            points = PointList()
            self.target_lists[Q] = points

        points.append(i)
        self._note_best(Q, rel.reciprocity, i)

    cdef void _reprocess_list(self, np.intp_t cluster, np.intp_t merged,
                              np.intp_t[:, ::1] inds, np.double_t[:, ::1] dists) except *:
        # Drop the list. Points inside the merged cluster lost their outsider
        # and are scored again. Everyone else keeps the stored edge and moves
        # to the merged cluster's list; that list's best is written once.
        cdef PointList points, dest
        cdef np.intp_t k, p, pos, best_i, n_ops
        cdef np.double_t v, best_v
        cdef Relation rel

        points = self.target_lists[cluster]
        self.target_lists[cluster] = None
        self.best_points[cluster] = -1
        self.best_values[cluster] = INF
        if points is None or points.size == 0:
            return

        dest = self.target_lists[merged]
        best_i = -1
        best_v = INF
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
            v = self.opt_values[p]
            if v < best_v or (v == best_v and p < best_i):
                best_v = v
                best_i = p

        if best_i >= 0:
            self._note_best(merged, best_v, best_i)

    cdef np.intp_t _join_bulks(self, np.intp_t a, np.intp_t b) except -1:
        cdef np.intp_t c
        cdef FloatIntMinHeap ha, hb

        c = self.B.union_bulks(a, b, a, b)
        self.bulk_size[c] = self.bulk_size[a] + self.bulk_size[b]
        self.bulk_state[a] = BULK_IDLE
        self.bulk_state[b] = BULK_IDLE
        if not self.bulks_ready:
            return c

        ha = self.bulk_edges[a]
        hb = self.bulk_edges[b]
        if ha.size < hb.size:
            ha, hb = hb, ha
        ha.extend_from(hb)
        self.bulk_edges[c] = ha
        self.bulk_edges[a] = None
        self.bulk_edges[b] = None

        ha = self.bulk_borders[a]
        hb = self.bulk_borders[b]
        if ha.size < hb.size:
            ha, hb = hb, ha
        ha.extend_from(hb)
        self.bulk_borders[c] = ha
        self.bulk_borders[a] = None
        self.bulk_borders[b] = None

        self.new_bulks.append(c)
        return c

    cdef np.double_t _bulk_border(self, np.intp_t c) except *:
        # Distance from the bulk to the nearest point outside it. Any edge
        # crossing the border is at least this long, and an edge value is
        # never below its length. A row without outsiders bounds by its last
        # distance. Keys only grow as the bulk grows, so the heap fixes lazily.
        cdef FloatIntMinHeap heap
        cdef np.intp_t x, r, r0, k

        heap = self.bulk_borders[c]
        k = self.max_neighbors_search
        while True:
            x = heap.vals[0]
            r0 = self.border_scan[x]
            r = r0
            while r < k and self.B.bulk_up(self.inds[x, r]) == c:
                r += 1
            if r == r0:
                return heap.keys[0]
            self.border_scan[x] = r
            heap.replace_root(self.dists[x, r] if r < k else self.dists[x, k - 1], x)

    cdef void _clean_border_heap(self):
        while self.border_heap.size and self.B.parent[self.border_heap.vals[0]] != 0:
            self.border_heap.pop()

    cdef np.double_t _other_border(self, np.intp_t b) except *:
        # Smallest border among the live bulks other than b.
        cdef np.double_t key, res
        cdef np.intp_t val

        self._clean_border_heap()
        if self.border_heap.size == 0:
            return INF
        if self.border_heap.vals[0] != b:
            return self.border_heap.keys[0]
        key = self.border_heap.keys[0]
        val = self.border_heap.vals[0]
        self.border_heap.pop()
        self._clean_border_heap()
        res = self.border_heap.keys[0] if self.border_heap.size else INF
        self.border_heap.push(key, val)
        return res

    cdef bint _is_safe(self, np.intp_t b, np.double_t v) except -1:
        # Edges between b and another bulk c are at least
        # max(border(b), border(c)), and merged bulks never border lower
        # than their parts. Below that, nothing outside b can reach b.
        cdef np.double_t t

        if not self.local_commits:
            return 0
        t = self.bulk_border[b]
        if v + self.PRECISION < t:
            return 1
        t = max(t, self._other_border(b))
        return v + self.PRECISION < t

    cdef bint _bulk_best(self, np.intp_t b, np.double_t* v, np.intp_t* i):
        cdef FloatIntMinHeap heap
        cdef np.intp_t p, j, Q

        heap = self.bulk_edges[b]
        while heap.size:
            p = heap.vals[0]
            j = self.opt_endpoints[p]
            if j >= 0:
                Q = self.U.mark_up(j)
                if self.best_points[Q] == p and self.best_values[Q] == heap.keys[0]:
                    v[0] = heap.keys[0]
                    i[0] = p
                    return 1
            heap.pop()
        return 0

    cdef void _activate(self, np.intp_t b) except *:
        if self.bulk_state[b] == BULK_ACTIVE:
            return
        self.bulk_state[b] = BULK_ACTIVE
        self.active_bulks.push(self.bulk_size[b], b)

    cdef void _settle_new_bulks(self) except *:
        # Borders of bulks born during the last merge; then wake blocked
        # bulks that the risen smallest border makes safe.
        cdef np.intp_t k, c, b, i, i2
        cdef np.double_t v, v2, floor

        for k in range(self.new_bulks.size):
            c = self.new_bulks.vals[k]
            if self.B.parent[c] != 0:
                continue
            self.bulk_border[c] = self._bulk_border(c)
            self.border_heap.push(self.bulk_border[c], c)
            self._activate(c)
        self.new_bulks.size = 0

        if not self.local_commits:
            return
        self._clean_border_heap()
        if self.border_heap.size == 0:
            return
        floor = self.border_heap.keys[0]
        if floor <= self.border_floor:
            return
        self.border_floor = floor
        while self.blocked_bulks.size and self.blocked_bulks.keys[0] + self.PRECISION < floor:
            v = self.blocked_bulks.keys[0]
            i = self.blocked_bulks.vals[0]
            self.blocked_bulks.pop()
            b = self.B.bulk_up(i)
            if self.bulk_state[b] != BULK_BLOCKED:
                continue
            if self._bulk_best(b, &v2, &i2) and i2 == i and v2 == v:
                self.bulk_state[b] = BULK_IDLE
                self._activate(b)

    cdef void _commit(self, np.intp_t i) except *:
        cdef np.intp_t j, P, Q, R

        j = self.opt_endpoints[i]
        P = self.U.mark_up(i)
        Q = self.U.mark_up(j)
        self.result_write(self.opt_values[i], i, j, self.opt_rank[i])
        R = self.U.union(i, j, P, Q)
        # Both reprocessed lists append outsiders onto this one buffer.
        self.target_lists[R] = PointList()
        self._reprocess_list(P, R, self.inds, self.dists)
        self._reprocess_list(Q, R, self.inds, self.dists)
        self._settle_new_bulks()

    cdef void _run_bulk(self, np.intp_t b) except *:
        # Commit the bulk's best edges while they are safe. A merge into a
        # larger bulk hands the work to the size queue.
        cdef np.intp_t i
        cdef np.double_t v

        while self.result_edges < self.num_points - 1:
            self._should_stop_mst()
            if not self._bulk_best(b, &v, &i):
                self.bulk_state[b] = BULK_IDLE
                return
            if not self._is_safe(b, v):
                self.bulk_state[b] = BULK_BLOCKED
                self.blocked_bulks.push(v, i)
                return
            self._commit(i)
            self.local_edges += 1
            if self.B.parent[b] != 0:
                return

    cdef void _ready_bulks(self) except *:
        # Heaps are built once after the initial filing, which already joined
        # bulks through the union-find alone.
        cdef np.intp_t N, x, b, Q
        cdef FloatIntMinHeap heap

        N = self.num_points
        for x in range(N):
            b = self.B.bulk_up(x)
            if self.bulk_edges[b] is None:
                self.bulk_edges[b] = FloatIntMinHeap()
                self.bulk_borders[b] = FloatIntMinHeap()
            self.border_scan[x] = 0
            (<FloatIntMinHeap> self.bulk_borders[b]).append_unsorted(self.dists[x, 0], x)
        for Q in range(self.U.next_label):
            x = self.best_points[Q]
            if x >= 0:
                (<FloatIntMinHeap> self.bulk_edges[self.B.bulk_up(x)]).append_unsorted(self.best_values[Q], x)
        self.bulks_ready = 1

        for x in range(N):
            b = self.B.bulk_up(x)
            if self.bulk_border[b] >= 0.:
                continue
            heap = self.bulk_edges[b]
            heap.heapify()
            heap = self.bulk_borders[b]
            heap.heapify()
            self.bulk_border[b] = self._bulk_border(b)
            self.border_heap.push(self.bulk_border[b], b)
            self._activate(b)

        self._clean_border_heap()
        if self.border_heap.size:
            self.border_floor = self.border_heap.keys[0]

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
        # Closest outsider of each point is appended to that target's list.
        # Each bulk's heap stores its lists' best edges. Merging retires both
        # lists. Only points inside the merged cluster are scored again;
        # outsiders are refiled under the new cluster with the stored edge.
        cdef:
            np.intp_t i, j, p, op, P, Q, \
                warn, infinitesimal, edge_cases
            np.double_t v, v2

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
        self.opt_values = self.opt_values_arr
        self.opt_endpoints = self.opt_endpoints_arr
        self.opt_rank = self.opt_rank_arr
        self.scan_from = self.scan_from_arr

        self.target_lists = [None] * (2 * N)
        self.best_values_arr = np.full(2 * N, INF)
        self.best_points_arr = np.full(2 * N, -1, dtype=np.intp)
        self.best_values = self.best_values_arr
        self.best_points = self.best_points_arr

        self.B = UnionFind(N, np.zeros(2 * N, dtype=np.intp))
        self.B.nullify()
        self.bulks_ready = 0
        self.bulk_edges = [None] * (2 * N)
        self.bulk_borders = [None] * (2 * N)
        self.bulk_size_arr = np.ones(2 * N, dtype=np.intp)
        self.bulk_border_arr = np.full(2 * N, -1.)
        self.bulk_state_arr = np.zeros(2 * N, dtype=np.intp)
        self.border_scan_arr = np.zeros(N, dtype=np.intp)
        self.bulk_size = self.bulk_size_arr
        self.bulk_border = self.bulk_border_arr
        self.bulk_state = self.bulk_state_arr
        self.border_scan = self.border_scan_arr
        self.active_bulks = IntIntMinHeap()
        self.blocked_bulks = FloatIntMinHeap()
        self.border_heap = FloatIntMinHeap()
        self.new_bulks = PointList()
        self.border_floor = -INF
        self.local_edges = 0
        self.global_edges = 0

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
        self.dists = dists
        self.inds = inds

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
                    self._join_bulks(p, op)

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

        self._ready_bulks()
        self.log.info(f'MSTree: {self.active_bulks.size} bulks, {self.result_edges:.0f} pure edges {100.*self.result_edges/self.num_points:.2f}%. Continue with branch connections.')

#### Main loop.
#### Smallest bulks commit their safe edges first. When every bulk is
#### blocked, the global best edge is committed; it is safe by definition.
        while self.result_edges < self.num_points - 1 :
            self._should_stop_mst()

            if self.active_bulks.size:
                P = self.active_bulks.vals[0]
                self.active_bulks.pop()
                if self.B.parent[P] != 0 or self.bulk_state[P] != BULK_ACTIVE:
                    continue
                self._run_bulk(P)
                continue

            P = -1
            while self.blocked_bulks.size:
                v = self.blocked_bulks.keys[0]
                i = self.blocked_bulks.vals[0]
                self.blocked_bulks.pop()
                Q = self.B.bulk_up(i)
                if self.bulk_state[Q] == BULK_BLOCKED and self._bulk_best(Q, &v2, &j) and j == i and v2 == v:
                    P = Q
                    break
            if P < 0:
                break
            self.bulk_state[P] = BULK_IDLE
            self._commit(i)
            self.global_edges += 1
            if self.B.parent[P] == 0:
                self._activate(P)

        self.log.info(f'MSTree: {self.local_edges} edges committed inside bulks, {self.global_edges} by global order.')
        return edge_cases
