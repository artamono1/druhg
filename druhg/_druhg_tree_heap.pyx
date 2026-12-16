# cython: language_level=3
# cython: boundscheck=False
# cython: nonecheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# cython: cdivision=True

# Typed min-heaps and a growable buffer of point ids.
# Author: Pavel Artamonov
# License: 3-clause BSD

cimport numpy as np
from cpython.mem cimport PyMem_Malloc, PyMem_Realloc, PyMem_Free
from libc.string cimport memcpy


ctypedef fused heap_key_t:
    np.double_t
    np.intp_t


cdef inline bint _heap_less(heap_key_t ka, np.intp_t va,
                            heap_key_t kb, np.intp_t vb) nogil:
    # Same order as Python heapq on (key, val) tuples.
    return ka < kb or (ka == kb and va < vb)


cdef inline void _note_pos(np.intp_t *pos_of, np.intp_t val, np.intp_t pos) noexcept nogil:
    if pos_of != NULL:
        pos_of[val] = pos


cdef inline void _heap_siftdown(heap_key_t *keys, np.intp_t *vals,
                                np.intp_t startpos, np.intp_t pos,
                                np.intp_t *pos_of) noexcept nogil:
    # Bubble newitem at pos up toward startpos (Python heapq._siftdown).
    cdef np.intp_t parentpos, new_val, parent_val
    cdef heap_key_t new_key, parent_key

    new_key = keys[pos]
    new_val = vals[pos]
    while pos > startpos:
        parentpos = (pos - 1) >> 1
        parent_key = keys[parentpos]
        parent_val = vals[parentpos]
        if not _heap_less(new_key, new_val, parent_key, parent_val):
            break
        keys[pos] = parent_key
        vals[pos] = parent_val
        _note_pos(pos_of, parent_val, pos)
        pos = parentpos
    keys[pos] = new_key
    vals[pos] = new_val
    _note_pos(pos_of, new_val, pos)


cdef inline void _heap_siftup(heap_key_t *keys, np.intp_t *vals,
                              np.intp_t endpos, np.intp_t pos,
                              np.intp_t *pos_of) noexcept nogil:
    # Bubble hole at pos down, then siftdown (Python heapq._siftup).
    cdef np.intp_t startpos, childpos, rightpos, new_val, child_val, right_val
    cdef heap_key_t new_key, child_key, right_key

    startpos = pos
    new_key = keys[pos]
    new_val = vals[pos]
    childpos = 2 * pos + 1
    while childpos < endpos:
        rightpos = childpos + 1
        child_key = keys[childpos]
        child_val = vals[childpos]
        if rightpos < endpos:
            right_key = keys[rightpos]
            right_val = vals[rightpos]
            if not _heap_less(child_key, child_val, right_key, right_val):
                childpos = rightpos
                child_key = right_key
                child_val = right_val
        keys[pos] = child_key
        vals[pos] = child_val
        _note_pos(pos_of, child_val, pos)
        pos = childpos
        childpos = 2 * pos + 1
    keys[pos] = new_key
    vals[pos] = new_val
    _heap_siftdown(keys, vals, startpos, pos, pos_of)


cdef class FloatIntMinHeap:
    """Typed binary min-heap of (float key, int payload) pairs."""

    def __cinit__(self, np.intp_t capacity=8):
        if capacity < 1:
            capacity = 1
        self.size = 0
        self.capacity = 0
        self.keys = NULL
        self.vals = NULL
        self.pos_of = NULL
        self.keys = <np.double_t *> PyMem_Malloc(capacity * sizeof(np.double_t))
        self.vals = <np.intp_t *> PyMem_Malloc(capacity * sizeof(np.intp_t))
        if self.keys == NULL or self.vals == NULL:
            raise MemoryError()
        self.capacity = capacity

    def __dealloc__(self):
        if self.keys != NULL:
            PyMem_Free(self.keys)
            self.keys = NULL
        if self.vals != NULL:
            PyMem_Free(self.vals)
            self.vals = NULL
        if self.pos_of != NULL:
            PyMem_Free(self.pos_of)
            self.pos_of = NULL

    cdef void _grow(self, np.intp_t need) except *:
        cdef np.intp_t new_cap
        cdef np.double_t *new_keys
        cdef np.intp_t *new_vals

        new_cap = self.capacity << 1
        if new_cap < need:
            new_cap = need
        new_keys = <np.double_t *> PyMem_Realloc(self.keys, new_cap * sizeof(np.double_t))
        if new_keys == NULL:
            raise MemoryError()
        self.keys = new_keys
        new_vals = <np.intp_t *> PyMem_Realloc(self.vals, new_cap * sizeof(np.intp_t))
        if new_vals == NULL:
            raise MemoryError()
        self.vals = new_vals
        self.capacity = new_cap

    cdef void _siftdown(self, np.intp_t startpos, np.intp_t pos) noexcept nogil:
        _heap_siftdown(self.keys, self.vals, startpos, pos, self.pos_of)

    cdef void _siftup(self, np.intp_t pos) noexcept nogil:
        _heap_siftup(self.keys, self.vals, self.size, pos, self.pos_of)

    cdef void enable_index(self, np.intp_t n) except *:
        # pos_of[payload] is the heap slot, or -1 when the payload is absent.
        # Indexed by cluster id, so n is the id space, not the heap capacity.
        cdef np.intp_t i

        if n < 1:
            n = 1
        if self.pos_of != NULL:
            PyMem_Free(self.pos_of)
            self.pos_of = NULL
        self.pos_of = <np.intp_t *> PyMem_Malloc(n * sizeof(np.intp_t))
        if self.pos_of == NULL:
            raise MemoryError()
        for i in range(n):
            self.pos_of[i] = -1

    cdef void push(self, np.double_t key, np.intp_t val) except *:
        cdef np.intp_t pos

        pos = self.size
        if pos >= self.capacity:
            self._grow(pos + 1)
        self.keys[pos] = key
        self.vals[pos] = val
        self.size = pos + 1
        self._siftdown(0, pos)

    cdef void append_unsorted(self, np.double_t key, np.intp_t val) except *:
        # Call heapify() before any heap operation.
        cdef np.intp_t pos

        pos = self.size
        if pos >= self.capacity:
            self._grow(pos + 1)
        self.keys[pos] = key
        self.vals[pos] = val
        self.size = pos + 1

    cdef void pop(self) noexcept nogil:
        cdef np.intp_t last

        _note_pos(self.pos_of, self.vals[0], -1)
        last = self.size - 1
        self.size = last
        if last > 0:
            self.keys[0] = self.keys[last]
            self.vals[0] = self.vals[last]
            _note_pos(self.pos_of, self.vals[0], 0)
            self._siftup(0)

    cdef void remove_at(self, np.intp_t pos) noexcept nogil:
        # Drop the entry at pos and restore the heap. pos_of of that payload becomes -1.
        cdef np.intp_t last, parentpos, val
        cdef np.double_t key

        if pos < 0 or pos >= self.size:
            return
        _note_pos(self.pos_of, self.vals[pos], -1)
        last = self.size - 1
        self.size = last
        if pos == last:
            return
        key = self.keys[last]
        val = self.vals[last]
        self.keys[pos] = key
        self.vals[pos] = val
        _note_pos(self.pos_of, val, pos)
        if pos > 0:
            parentpos = (pos - 1) >> 1
            if _heap_less(key, val, self.keys[parentpos], self.vals[parentpos]):
                self._siftdown(0, pos)
                return
        self._siftup(pos)

    cdef void update_at(self, np.intp_t pos, np.double_t key) noexcept nogil:
        cdef np.double_t old

        if pos < 0 or pos >= self.size:
            return
        old = self.keys[pos]
        if old == key:
            return
        self.keys[pos] = key
        if key < old:
            self._siftdown(0, pos)
        else:
            self._siftup(pos)

    cdef void replace_root(self, np.double_t key, np.intp_t val) noexcept nogil:
        # Same payload set as pop()+push(), one sift instead of two.
        if self.pos_of != NULL and self.vals[0] != val:
            self.pos_of[self.vals[0]] = -1
        self.keys[0] = key
        self.vals[0] = val
        _note_pos(self.pos_of, val, 0)
        if self.size > 1:
            self._siftup(0)

    cdef void heapify(self) noexcept nogil:
        cdef np.intp_t i

        i = self.size >> 1
        while i != 0:
            i -= 1
            self._siftup(i)

    cdef void extend_from(self, FloatIntMinHeap other) except *:
        # Union-by-size often appends a tiny donor onto a large heap.
        # Floyd heapify of the combined array is O(|large|) and becomes
        # quadratic if size-1 bulks keep merging into a growing bulk.
        # Inserting |small| items is O(|small| log |large|); keep Floyd
        # only when the two heaps are close in size.
        cdef np.intp_t i, n, need, pos
        cdef np.double_t *okeys
        cdef np.intp_t *ovals
        cdef np.double_t *tmp_keys
        cdef np.intp_t *tmp_vals

        n = other.size
        if n == 0:
            return

        if self.size == 0:
            # Donor is already a valid heap; swap buffers instead of copying.
            tmp_keys = self.keys
            tmp_vals = self.vals
            self.keys = other.keys
            self.vals = other.vals
            other.keys = tmp_keys
            other.vals = tmp_vals
            self.size = n
            need = self.capacity
            self.capacity = other.capacity
            other.capacity = need
            other.size = 0
            return

        need = self.size + n
        if need > self.capacity:
            self._grow(need)

        okeys = other.keys
        ovals = other.vals
        if n > 1 and n * 8 >= need:
            memcpy(self.keys + self.size, okeys, n * sizeof(np.double_t))
            memcpy(self.vals + self.size, ovals, n * sizeof(np.intp_t))
            self.size = need
            self.heapify()
            return

        for i in range(n):
            pos = self.size
            self.keys[pos] = okeys[i]
            self.vals[pos] = ovals[i]
            self.size = pos + 1
            self._siftdown(0, pos)


cdef class IntIntMinHeap:
    """Typed binary min-heap of (int key, int payload) pairs."""

    def __cinit__(self, np.intp_t capacity=8):
        if capacity < 1:
            capacity = 1
        self.size = 0
        self.capacity = 0
        self.keys = NULL
        self.vals = NULL
        self.keys = <np.intp_t *> PyMem_Malloc(capacity * sizeof(np.intp_t))
        self.vals = <np.intp_t *> PyMem_Malloc(capacity * sizeof(np.intp_t))
        if self.keys == NULL or self.vals == NULL:
            raise MemoryError()
        self.capacity = capacity

    def __dealloc__(self):
        if self.keys != NULL:
            PyMem_Free(self.keys)
            self.keys = NULL
        if self.vals != NULL:
            PyMem_Free(self.vals)
            self.vals = NULL

    cdef void _grow(self, np.intp_t need) except *:
        cdef np.intp_t new_cap
        cdef np.intp_t *new_keys
        cdef np.intp_t *new_vals

        new_cap = self.capacity << 1
        if new_cap < need:
            new_cap = need
        new_keys = <np.intp_t *> PyMem_Realloc(self.keys, new_cap * sizeof(np.intp_t))
        if new_keys == NULL:
            raise MemoryError()
        self.keys = new_keys
        new_vals = <np.intp_t *> PyMem_Realloc(self.vals, new_cap * sizeof(np.intp_t))
        if new_vals == NULL:
            raise MemoryError()
        self.vals = new_vals
        self.capacity = new_cap

    cdef void _siftdown(self, np.intp_t startpos, np.intp_t pos) noexcept nogil:
        _heap_siftdown(self.keys, self.vals, startpos, pos, NULL)

    cdef void _siftup(self, np.intp_t pos) noexcept nogil:
        _heap_siftup(self.keys, self.vals, self.size, pos, NULL)

    cdef void push(self, np.intp_t key, np.intp_t val) except *:
        cdef np.intp_t pos

        pos = self.size
        if pos >= self.capacity:
            self._grow(pos + 1)
        self.keys[pos] = key
        self.vals[pos] = val
        self.size = pos + 1
        self._siftdown(0, pos)

    cdef void append_unsorted(self, np.intp_t key, np.intp_t val) except *:
        cdef np.intp_t pos

        pos = self.size
        if pos >= self.capacity:
            self._grow(pos + 1)
        self.keys[pos] = key
        self.vals[pos] = val
        self.size = pos + 1

    cdef void pop(self) noexcept nogil:
        cdef np.intp_t last

        last = self.size - 1
        self.size = last
        if last > 0:
            self.keys[0] = self.keys[last]
            self.vals[0] = self.vals[last]
            self._siftup(0)

    cdef void heapify(self) noexcept nogil:
        cdef np.intp_t i

        i = self.size >> 1
        while i != 0:
            i -= 1
            self._siftup(i)


cdef class PointList:
    """Growable buffer of point ids."""

    def __cinit__(self, np.intp_t capacity=8):
        if capacity < 1:
            capacity = 1
        self.size = 0
        self.capacity = 0
        self.vals = NULL
        self.vals = <np.intp_t *> PyMem_Malloc(capacity * sizeof(np.intp_t))
        if self.vals == NULL:
            raise MemoryError()
        self.capacity = capacity

    def __dealloc__(self):
        if self.vals != NULL:
            PyMem_Free(self.vals)
            self.vals = NULL

    cdef void append(self, np.intp_t val) except *:
        cdef np.intp_t new_cap
        cdef np.intp_t *new_vals

        if self.size >= self.capacity:
            new_cap = self.capacity << 1
            if new_cap < self.size + 1:
                new_cap = self.size + 1
            new_vals = <np.intp_t *> PyMem_Realloc(self.vals, new_cap * sizeof(np.intp_t))
            if new_vals == NULL:
                raise MemoryError()
            self.vals = new_vals
            self.capacity = new_cap
        self.vals[self.size] = val
        self.size += 1
