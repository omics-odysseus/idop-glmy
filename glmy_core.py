"""Regular GLMY: full-graph H0, fixed 2-core and incremental edge insertion.
Based on idopNetworkAPP d950073a. Every higher kernel is solved as a whole.
"""
from collections import defaultdict
from math import inf
from numbers import Integral

import pandas as pd

import _idop_reference as ref


def _limit(n, edges, dimension, limit):
    if n > limit:
        raise ValueError("max_paths exceeded by the vertex set")
    count = n + len(edges)
    if dimension:
        incoming, outgoing = [0] * n, [0] * n
        for i, j in edges:
            outgoing[i] += 1
            incoming[j] += 1
        count += sum(a * b for a, b in zip(incoming, outgoing))
        if dimension == 2:
            count += sum(incoming[i] * outgoing[j] for i, j in edges)
    if count > limit:
        raise ValueError("max_paths exceeded; reduce max_dim or graph size")


def _core(n, edges):
    # Use the final simple skeleton only for peeling, never as the filtered graph.
    neighbours = [set() for _ in range(n)]
    for i, j in edges:
        neighbours[i].add(j)
        neighbours[j].add(i)
    leaves = [i for i, hood in enumerate(neighbours) if len(hood) == 1]
    while leaves:
        i = leaves.pop()
        if not neighbours[i]:
            continue
        j = neighbours[i].pop()
        neighbours[j].remove(i)
        if len(neighbours[j]) == 1:
            leaves.append(j)
    keep = [i for i, hood in enumerate(neighbours) if hood]
    return keep, {(i, j): w for (i, j), w in edges.items() if neighbours[i] and neighbours[j]}


def _components(labels, edges, want):
    # No path compression: at a tie the original reduced column fixes the H0 representative.
    parent = [-1] * len(labels)
    rows = []
    for (i, j), t in sorted(edges.items(), key=lambda item: (item[1], item[0][0])):
        while i != j:
            if i < j:
                i, j = j, i
            if parent[i] == -1:
                parent[i] = j
                if t > 0:
                    pair = ((labels[j],), (labels[i],)) if want else ()
                    rows.append((0, 0., t, pair))
                break
            i = parent[i]
    for i, j in enumerate(parent):
        if j == -1:
            rows.append((0, 0., inf, ((labels[i],),) if want else ()))
    return rows


class _Level:
    def __init__(self, events, n):
        self.events = events
        self.columns = [0] * n
        self.active = 0

    def at(self, t):
        for i, toggle in self.events.get(t, ()):
            self.active |= 1 << i
            self.columns[i] ^= toggle
        return ref._kernel((i, self.columns[i]) for i in ref._bits(self.active))


def _paths(keep, edges, dimension):
    adjacency = {v: [] for v in keep}
    for i, j in edges:
        adjacency[i].append(j)
    paths = [None, [(i, j) for i in keep for j in adjacency[i]]]
    times = [edges[p] for p in paths[1]]
    pending = defaultdict(list)
    for i, t in enumerate(times):
        pending[t].append(i)
    boundary = [None, [(1 << i) | (1 << j) for i, j in paths[1]]]
    levels = [None, None]
    for degree in range(2, dimension + 2):
        index = {p: i for i, p in enumerate(paths[-1])}
        new_paths, new_times, columns = [], [], []
        events = defaultdict(list)
        for prev, enter in zip(paths[-1], times):
            for end in adjacency[prev[-1]]:
                path = prev + (end,)
                t = max(enter, edges[prev[-1], end])
                i = len(new_paths)
                new_paths.append(path)
                new_times.append(t)
                column = mask = 0
                for face in ref._regular_faces(path):
                    j = index.setdefault(face, len(index))
                    bit = 1 << j
                    column ^= bit
                    if j >= len(times):
                        mask ^= bit
                    elif times[j] > t:
                        mask ^= bit
                        # A new shortcut can release an old path even if no new
                        # path of this degree is born at that threshold.
                        events[times[j]].append((i, bit))
                columns.append(column)
                events[t].append((i, mask))
        paths.append(new_paths)
        times = new_times
        boundary.append(columns)
        levels.append(_Level(events, len(columns)))
    return paths, pending, boundary, levels

def _higher(labels, keep, edges, dimension, representatives):
    paths, pending, boundary, levels = _paths(keep, edges, dimension)
    omega = [ref._Basis() for _ in paths]
    reducers = [{} for _ in paths]
    births = [{} for _ in paths]
    basis_paths = [[] for _ in paths]
    rows = []

    def translate(p, vector):
        return tuple(tuple(labels[v] for v in paths[p][i]) for i in ref._bits(vector))

    for t in sorted(pending):
        for p in range(1, dimension + 2):
            if p == 1:
                candidates = (1 << i for i in pending[t])
            else:
                candidates = levels[p].at(t)
            for vector in candidates:
                k = len(omega[p].rows)
                if not omega[p].add(vector, k):
                    continue
                if representatives and p <= dimension:
                    basis_paths[p].append(vector)
                out = 0
                for i in ref._bits(vector):
                    out ^= boundary[p][i]
                col = out if p == 1 else omega[p - 1].coordinates(out)
                transform = vector if representatives and p <= dimension else 0
                while col:
                    pivot = col.bit_length() - 1
                    other = reducers[p].get(pivot)
                    if other is None:
                        break
                    col ^= other[0]
                    transform ^= other[1]
                if not col:
                    if p <= dimension:
                        births[p][k] = (t, transform)
                    continue
                reducers[p][pivot] = (col, transform)
                if p == 1:
                    continue
                birth, _ = births[p - 1].pop(pivot)
                if birth < t:
                    reps = ()
                    if representatives:
                        cycle = 0
                        for j in ref._bits(col):
                            cycle ^= basis_paths[p - 1][j]
                        reps = translate(p - 1, cycle)
                    rows.append((p - 1, birth, t, reps))
    for p in range(1, dimension + 1):
        for birth, transform in births[p].values():
            rows.append((p, birth, inf, translate(p, transform) if representatives else ()))
    return rows


def _pack(rows, dimension, final_t, return_reps):
    rows.sort(key=lambda r: r[:3])
    cols = ("dimension", "birth", "death")
    table = pd.DataFrame([r[:3] for r in rows], columns=cols)
    if not rows:
        table = table.astype(dict(dimension=int, birth=float, death=float))
    table.attrs.update(coefficient_field="F_2", filtration="abs(weight) <= t",
                       vertex_birth=0., max_dim=int(dimension), final_threshold=final_t)
    if not return_reps:
        return table
    grouped = [[] for _ in range(dimension + 1)]
    for p, b, d, paths in reversed(rows):
        seq = grouped[p]
        seq.append(ref.HomologyRepresentative(p, len(seq) + 1, b, d, paths))
    return table, [rep for seq in grouped for rep in seq]


def compute_barcode(edgelist, max_dim=2, *, nodes=None, max_paths=100_000,
                    return_representatives=False):
    """As in idopNetwork, the optional representatives cover every requested degree."""
    if isinstance(max_dim, bool) or not isinstance(max_dim, Integral) or max_dim < 0:
        raise ValueError("max_dim must be a nonnegative integer")
    if isinstance(max_paths, bool) or not isinstance(max_paths, Integral) or max_paths < 1:
        raise ValueError("max_paths must be a positive integer")
    if max_dim > 2:
        return ref.compute_barcode(edgelist, max_dim, nodes=nodes, max_paths=max_paths,
                                   return_representatives=return_representatives)
    labels, edges = ref._prepare_edges(edgelist, nodes)
    n = len(labels)
    _limit(n, edges, max_dim, max_paths)
    rows = _components(labels, edges, return_representatives)
    if max_dim:
        keep, sub = _core(n, edges)
        if sub:
            rows += _higher(labels, keep, sub, max_dim, return_representatives)
    return _pack(rows, max_dim, max(edges.values(), default=0.), return_representatives)
