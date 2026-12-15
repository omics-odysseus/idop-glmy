# idop-glmy

**Which genes lie on alternative routes to the same target?** In a directed gene network, an H₁ feature can arise from two routes that converge on a target. `idop-glmy` computes persistent path homology across edge-weight thresholds and traces individual intervals back to the edges involved.

On 63 views of gene networks from three single-cell datasets, **idop-glmy computed H₀ through H₂ in 95.41 ms** per batch. This was **4.55× faster than idopNetwork** and **21.70× faster than PathHomFast**. All three returned identical persistence intervals.

## Two routes to one target

In a 145-gene module from GSE103322, the full network has four persistent H₁ features. Keeping only positive edges or only negative edges gives zero in each case. Which edges make up one of these features?

![From a gene network to its core, edge filtration and barcodes, with performance comparisons and two paths to node 53](benchmarks/performance.png)

[Vector figure](benchmarks/performance.pdf) · [Run the example](#run-the-example) · [Benchmark data](benchmarks/summary.csv)

**Follow the last bar in panel d to panel h.** At |weight| ≈ 0.90384, the negative edge **82 → 119** enters. One representative of the new H₁ class consists of two routes:

- **106 → 82 → 119 → 53** includes the negative edge.
- **106 → 115 → 53** uses positive edges throughout.

Both routes start at 106 and end at 53. The feature persists to the last threshold. In a study with gene names, these paths identify the intermediates to examine when comparing cell populations. The example uses the local node numbers in the public edge table.

<details>
<summary>Figure guide</summary>

- **a–b.** The undirected skeleton highlights the 13 vertices retained from 145. Panel b shows the 19 directed edges between them, coloured by sign. The full network has 152 directed edges.
- **c–d.** Dark squares mark newly active edges and pale squares mark retained edges at each of 19 core thresholds. The paired bars show H₁ intervals in birth order for idopNetwork and idop-glmy. Arrows mark intervals that survive the final threshold.
- **e–f.** Median batch time and interquartile range over 12 rounds; largest Python allocation peak for a single view in a separate memory pass.
- **g.** Each point compares median times through H₂ for one network view. A ratio above one favours idop-glmy.
- **h.** The two routes together represent one class. The counts below them refer to the entire module: all edges (152), positive edges (111), and negative edges (41).

</details>

## Where the computation changes

1. **Peel branches once.** Compute H₀ on the full graph, keeping isolated genes. For H₁ and H₂, repeatedly remove vertices with fewer than two distinct neighbours in the final undirected skeleton. Keep the original directions and weights in the resulting 2-core. Across the 21 full networks, this reduced the edge set for higher-dimensional work from **1,010 to 84**.
2. **Insert each edge once.** Process equal absolute weights together. At the next threshold, add newly active edges and reuse the previous reduction. Higher-dimensional kernel calculations use all active columns at that level.

## Benchmark

| Primary workload | idopNetwork | PathHomFast | idop-glmy |
|---|---:|---:|---:|
| H₀–H₁, median total time | 413.76 ms | **23.73 ms** | 95.75 ms |
| H₀–H₂, median total time | 433.79 ms | 2,070.02 ms | **95.41 ms** |
| H₀–H₂, largest single-view traced peak | 390.37 KiB | 534.60 KiB | **120.43 KiB** |

For H₀–H₂, idop-glmy had the lowest batch time in all 12 rounds. The largest single-view peak measured by `tracemalloc` fell by **69.2%** relative to idopNetwork. It was faster than PathHomFast on 35 of the 63 views; PathHomFast won the other 28, each with 1–10 edges. For H₀–H₁ alone, PathHomFast had the lowest batch time.

**Agreement.** The 63 primary views and 21 development views gave exactly matching barcodes and **8,694 matching Betti values** through H₂. These networks yielded five H₁ intervals and no H₂ intervals. Controlled graphs supplied nonempty H₂ tests: all three implementations recovered one interval in a single cone construction and twelve in six staggered copies.

<details>
<summary>Inputs and measurements</summary>

Each of GSE172577, GSE181919 and GSE103322 contributed a 320-gene panel, with one network between modules and six within modules. We analysed each network with all edges, positive edges only and negative edges only, keeping the same vertices. A separate 192-gene development panel from GSE215403 contributed 21 additional views.

Each of the six program orders ran twice per dataset and depth. We summed time across the primary views in each round and report the median of 12 totals. Timing ran from ordered vertices and edge triples to barcode return, including input conversion. Network inference, representative extraction, file I/O and plotting ran outside the timer. We used Python's `tracemalloc` separately to measure allocations during one call per view.

Intel Core i7-14650HX, one worker, single-threaded numerical libraries, Python 3.12.14, NumPy 2.3.5 and pandas 3.0.1.

</details>

## Run the example

Use Python 3.10+ with NumPy and pandas. Run from the repository root with [glmy_core.py](glmy_core.py) and [_idop_reference.py](_idop_reference.py) together.

```python
import pandas as pd
from glmy_core import compute_barcode

networks = pd.read_csv("benchmarks/networks.csv", float_precision="round_trip")
m = networks[(networks.dataset == "GSE103322") & (networks.network == 1)]
nodes = range(int(m.nodes.iloc[0]))
edges = m[["source", "target", "weight"]]
bars, reps = compute_barcode(
    edges, nodes=nodes, max_dim=2, return_representatives=True
)

last = max((r for r in reps if r.dimension == 1), key=lambda r: r.birth)
print(round(last.birth, 5), last.paths)
print("All edges:", (bars.dimension == 1).sum())
for label, subset in [("Positive", edges[edges.weight > 0]),
                      ("Negative", edges[edges.weight < 0])]:
    b = compute_barcode(subset, nodes=nodes, max_dim=2)
    print(label, (b.dimension == 1).sum())
```

**Your network.** Pass a DataFrame or CSV with `source`, `target` and `weight`. Use gene names as node labels and pass every gene in `nodes` to retain isolates. Omit self-loops. For repeated directed pairs the smallest absolute weight determines entry.

**Reading the output.** Vertices enter at zero. Each directed edge enters when |weight| ≤ t. The output lists the dimension and interval [birth, death), with infinity for surviving classes. Use `return_representatives=True` to retrieve the paths. For separate sign analyses, split the signed input before computing each barcode.

The implementation computes ordinary regular path homology over F₂. The default path limit is 100,000. Requests above H₂ use the bundled reference implementation.

## Reproduce the comparison

**Redraw the figure** from the archived CSVs with Matplotlib. This writes `redraw.png` and `redraw.pdf` in the current directory.

```bash
python benchmarks/figure.py redraw
```

Download and extract [PathHomFast 0.4.0 at revision 0184cfa8](https://github.com/WeilabMSU/PathHom/tree/0184cfa8b5f2fd44d4132853871467a9d6d08e4d). Pass the directory containing `pathhomfast/` to the runner:

```bash
python benchmarks/run.py --pathhom /path/to/PathHom --rounds 12 --memory --out rerun
```

The runner uses a new output directory and checks both depths on the primary networks and three synthetic controls. The archive includes summary measurements for the development panel; the bundled input covers the three primary datasets.

- [Primary inputs](benchmarks/networks.csv): signed edge weights and vertex counts from [idop-fast v0.1.0](https://doi.org/10.5281/zenodo.25173493). Vertex indices are local to each graph. Network 0 connects modules; the other networks connect genes within modules.
- [Summary](benchmarks/summary.csv) · [Agreement](benchmarks/agreement.csv) · [Timings](benchmarks/times.csv) · [Memory](benchmarks/memory.csv). In these tables, `TwoSteps` denotes idop-glmy. The primary timing field is `from_edges_ns`.

## Credit

**idop-glmy v0.1.0 — Jiaqi Tang.** [Citation](CITATION.cff) · [MIT license](LICENSE).

This independent extension uses the numerical routines in [Yu Wang’s idopNetworkAPP](https://github.com/Yu-Wang-0923/idopNetworkAPP/blob/d950073a70a72a5c978ce8bf2d141569bd59a3bf/packages/idopnetwork/src/idopnetwork/analysis/regular_glmy/plot_barcode.py). The bundled reference omits plotting and command-line code. Prior work includes [branch pruning for path homology](https://doi.org/10.1007/s41109-021-00441-z) and [incremental one-dimensional persistence](https://doi.org/10.4230/LIPIcs.SoCG.2020.36). [PathHomFast](https://github.com/WeilabMSU/PathHom) is an external comparator.
