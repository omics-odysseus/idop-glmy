"""Compare public barcode APIs on the same ordered vertex and edge tuples."""
from pathlib import Path
import argparse
from collections import defaultdict
import csv
import gc
import itertools
import os
import sys
import tracemalloc
import warnings
from time import perf_counter_ns

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import pandas as pd
import numpy as np
import glmy_core
import _idop_reference as original

COLUMNS = ["source", "target", "weight"]
METHODS = ("PathHomFast", "TwoSteps", "idopNetwork")
PAIRS = tuple(itertools.permutations(METHODS))



def controls():
    cone = [(i, j, 1.) for i in range(4) for j in range(2*(i//2+1), 2*(i//2+2))]
    cone += [(i, 6, 2.) for i in range(6)]
    # Independent cones; stagger the edges to exercise a longer filtration.
    six = [(7*k+i, 7*k+j, w + 0.01*k + 0.0001*t)
           for k in range(6) for t, (i, j, w) in enumerate(cone)]
    cycle = [(0, 1, 1.), (1, 2, 1.), (2, 0, 1.), (0, 2, 2.)]
    return {"cycle": (4, cycle), "cone": (8, cone), "six_cones": (42, six)}


def problem(key, view, n, rows):
    edges = tuple((int(i), int(j), abs(float(w))) for i, j, w in rows)
    return key, view, tuple(range(n)), edges


def invoke(method, vertices, edges, d, verify=False):
    t0 = perf_counter_ns()
    if method == "PathHomFast":
        engine = ph.PersistentPathHomology.from_weighted_edges(vertices, edges)
        t1 = perf_counter_ns()
        result = engine.compute(max_dimension=d, max_paths=100_000,
                                include_diagonal=False, verify_low_dimensions=verify)
    else:
        frame = pd.DataFrame.from_records(edges, columns=COLUMNS)
        func = glmy_core.compute_barcode if method == "TwoSteps" else original.compute_barcode
        t1 = perf_counter_ns()
        result = func(frame, max_dim=d, nodes=vertices, max_paths=100_000,
                      return_representatives=False)
    t2 = perf_counter_ns()
    return result, t2-t0, t2-t1


def signature(result):
    if isinstance(result, pd.DataFrame):
        return sorted(result.itertuples(index=False, name=None))
    return sorted((x.dimension, x.birth, x.death) for x in result.intervals)


def validate(name, item, d):
    key, view, vertices, rows = item
    events = sorted({0., *(w for i, j, w in rows)})
    core, subgraph = glmy_core._core(len(vertices), {(i,j): w for i,j,w in rows})
    codes = {}
    for method in METHODS:
        result, _, _ = invoke(method, vertices, rows, d, verify=True)
        codes[method] = signature(result)
    ref = codes["idopNetwork"]
    for method, code in codes.items():
        if code != ref:
            raise ValueError((name, key, view, d, method, "different intervals"))
    # Count live intervals directly at every distinct threshold as a second readout.
    full = pd.DataFrame(ref, columns=["dimension", "birth", "death"])
    for k in range(d+1):
        bars = full[full.dimension == k]
        counts = (np.searchsorted(np.sort(bars.birth), events, side="right")
                  - np.searchsorted(np.sort(bars.death), events, side="right"))
        for method in METHODS[:2]:
            alive = np.zeros(len(events), dtype=int)
            for h, b, death in codes[method]:
                if h == k:
                    alive += (b <= np.asarray(events)) & (np.asarray(events) < death)
            np.testing.assert_array_equal(alive, counts)
    nonzero = [r for r in ref if r[0] > 0]
    if name == "cycle":
        assert nonzero == [(1, 1., 2.)]
    if name == "cone" and d == 2:
        assert nonzero == [(2, 1., 2.)]
    if name == "six_cones" and d == 2:
        # Staggering gives each cone a second, short-lived H2 class.
        assert sum(r[0] == 2 for r in ref) == 12
    record = dict(dataset=name, network=key, view=view, max_dim=d, nodes=len(vertices),
                  edges=len(rows), core_nodes=len(core), core_edges=len(subgraph),
                  levels=len(events), H0=int((full.dimension == 0).sum()),
                  H1=int((full.dimension == 1).sum()),
                  H2=int((full.dimension == 2).sum()) if d==2 else None,
                  betti_entries=len(events)*(d+1), exact_intervals=True, exact_betti=True)
    return record, ref


def timed(groups, references, rounds):
    for rep in range(rounds):
        for index, (name, group) in enumerate(groups.items()):
            for d in ((1, 2) if (rep+index)%2 == 0 else (2, 1)):
                order = PAIRS[(rep+index+d) % len(PAIRS)]
                for pos, method in enumerate(order):
                    gc.collect()
                    for key, view, vertices, rows in group:
                        result, total, native = invoke(method, vertices, rows, d)
                        if signature(result) != references[name, key, view, d]:
                            raise ValueError((name, key, view, d, method, rep))
                        del result
                        yield dict(dataset=name, network=key, view=view, max_dim=d, rep=rep+1,
                                   position=pos+1, method=method, from_edges_ns=total, native_ns=native)
        if (rep + 1) % 3 == 0:
            print("Timing:", rep+1, "/", rounds, flush=True)


def memory(groups, references):
    for name, group in groups.items():
        for d, method in itertools.product((1,2), METHODS):
            gc.collect()
            for key, view, vertices, rows in group:
                tracemalloc.start()
                try:
                    result, _, _ = invoke(method, vertices, rows, d)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                if signature(result) != references[name, key, view, d]:
                    raise ValueError((name, key, view, d, method, "memory"))
                del result
                yield dict(dataset=name, network=key, view=view, max_dim=d, method=method,
                           peak_traced_bytes=peak)
        print("Memory:", name, flush=True)


def networks():
    graphs = defaultdict(list)
    with (here / "networks.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            graph = row["dataset"], row["network"], int(row["nodes"])
            graphs[graph].append((int(row["source"]), int(row["target"]), float(row["weight"])))
    groups = defaultdict(list)
    for (dataset, key, n), edges in graphs.items():
        for sign, selected in (("all", edges), ("positive", [r for r in edges if r[2] > 0]),
                                ("negative", [r for r in edges if r[2] < 0])):
            groups[dataset].append(problem(key, sign, n, selected))
    return groups


def write(dest, name, data):
    if dest:
        data.to_csv(dest / name, mode="x", index=False)


def main():
    global ph
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pathhom", type=Path, help="PathHom repository root containing pathhomfast/")
    parser.add_argument("--out", type=Path, help="New directory for CSV output")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    if args.pathhom:
        sys.path.insert(0, str(args.pathhom.resolve()))
    import pathhomfast as ph
    warnings.filterwarnings("ignore", category=ph.HigherDimensionWarning)
    groups = networks()
    for name, (n, rows) in controls().items():
        groups[name] = [problem(0, "all", n, rows)]
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    checks, references = [], {}
    for name, group in groups.items():
        for item, d in itertools.product(group, (1,2)):
            rec, ref = validate(name, item, d)
            checks.append(rec)
            references[name, item[0], item[1], d] = ref
        print("Agreed:", name, len(group), "views, both depths", flush=True)
    write(args.out, "agreement.csv", pd.DataFrame(checks))
    runs = pd.DataFrame(timed(groups, references, args.rounds))
    write(args.out, "times.csv", runs)
    primary = runs[runs.dataset.str.startswith("GSE")]
    totals = primary.groupby(["max_dim", "method", "rep"]).from_edges_ns.sum()
    print("Median time for all primary views (ms)")
    print((totals.groupby(level=[0,1]).median().unstack()/1e6).round(3))
    if args.memory:
        write(args.out, "memory.csv", pd.DataFrame(memory(groups, references)))
    print("Done", flush=True)


if __name__ == "__main__":
    main()
