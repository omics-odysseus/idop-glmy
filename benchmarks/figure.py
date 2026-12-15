"""Rebuild the eight panels from the published edge list and measurements."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib.patches import FancyArrowPatch

data = Path(__file__).resolve().parent
sys.path.insert(0, str(data.parent))
from glmy_core import compute_barcode, _core
import _idop_reference as reference

PRIMARY = ["GSE172577", "GSE181919", "GSE103322"]
METHODS = ["idopNetwork", "PathHomFast", "TwoSteps"]
LABELS = ["idopNetwork", "PathHomFast", "idop-glmy"]
INK, GRAY, LINE = "#173148", "#536878", "#DFE7EC"
GREEN, BLUE, PEACH = "#007D70", "#4666AC", "#CB552A"
MUTED, PALE = "#879AAD", "#BED7DB"
WIDTH, HEIGHT = 201, 123
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7, "axes.labelsize": 7.5,
    "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": MUTED,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .65,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "legend.frameon": False, "legend.fontsize": 6.7, "pdf.fonttype": 42,
    "svg.fonttype": "none", "savefig.facecolor": "white",
})


def example():
    table = pd.read_csv(data / "networks.csv", float_precision="round_trip")
    panel = table[(table.dataset == "GSE103322") & (table.network == 1)]
    n = int(panel.nodes.iloc[0])
    frame = panel[["source", "target", "weight"]].copy()
    edges = {(u, v): w for u, v, w in frame.itertuples(index=False, name=None)}
    nodes, core = _core(n, edges)
    fast, reps = compute_barcode(frame, nodes=range(n), max_dim=2, return_representatives=True)
    ref = reference.compute_barcode(frame, nodes=range(n), max_dim=2)
    bars = [t[t.dimension == 1].sort_values("birth") for t in (ref, fast)]
    counts = [len(bars[1])]
    for mask in (frame.weight > 0, frame.weight < 0):
        b = compute_barcode(frame.loc[mask], nodes=range(n), max_dim=2)
        counts.append(int((b.dimension == 1).sum()))
    last = max((r for r in reps if r.dimension == 1), key=lambda r: r.birth)
    return n, edges, nodes, core, bars, counts, last


def key(ax, items, anchor=(0, 1.01)):
    handles = [Line2D([], [], ls="none", marker=m, ms=4.8, mec="none",
                      mfc=c, label=name) for name, c, m in items]
    ax.legend(handles=handles, loc="lower left", ncol=len(items),
              bbox_to_anchor=anchor, borderaxespad=0, handlelength=.8,
              handletextpad=.35, columnspacing=1.25, borderpad=0)


def blank(ax):
    ax.set_axis_off()
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LINE, linewidth=.55)


def arrows(ax, xy, links, labels, radius=8):
    for (u, v), weight in links.items():
        ax.add_patch(FancyArrowPatch(xy[u], xy[v], arrowstyle="-|>", mutation_scale=7.4,
                     shrinkA=radius+.45, shrinkB=radius+.85, lw=1.05,
                     color=GREEN if weight > 0 else PEACH))
    for u in labels:
        x, y = xy[u]
        ax.scatter(x, y, s=(radius*2)**2, color=INK, linewidths=0, zorder=3)
        ax.text(x, y, str(u), ha="center", va="center", color="white",
                fontsize=6.5, fontweight="medium", zorder=4)


def networks(ax, bx, n, edges, nodes, core):
    blank(ax)
    blank(bx)
    key(ax, [("Peripheral", MUTED, "o"), ("2-core", GREEN, "o")])
    key(bx, [("Positive", GREEN, "s"), ("Negative", PEACH, "s")])
    # Fixed positions make the same numbered nodes easy to find on each redraw.
    xy = {106:(16,108), 82:(185,108), 48:(109,12), 53:(111,75), 3:(84,46),
          34:(77,94), 115:(58,76), 109:(55,55), 119:(153,77),
          0:(13,14), 75:(45,31), 62:(149,38), 143:(187,15)}
    arrows(bx, xy, core, nodes)
    pos = {i:np.array([58+(x-16)*.53, 69+(y-108)*.47]) for i,(x,y) in xy.items()}
    skeleton = {tuple(sorted(pair)) for pair in edges}
    for hub, start, end, radius in ((106, 26, 265, 51), (82, -69, 147, 44)):
        leaves = sorted(v for pair in skeleton if hub in pair for v in pair if v not in nodes)
        if hub == 106:
            leaves.insert(8, leaves.pop(leaves.index(77)))
        for i, t in zip(leaves, np.deg2rad(np.linspace(start, end, len(leaves)))):
            pos[i] = pos[hub] + radius*np.array([np.cos(t),np.sin(t)])
    pos[136] = pos[77] + .14*(pos[77]-pos[106])
    for u,v in sorted(skeleton):
        inside = u in nodes and v in nodes
        ax.plot(*zip(pos[u],pos[v]), color=GREEN if inside else "#B4C5D0",
                lw=.85 if inside else .42, zorder=2 if inside else 1)
    for group, color, size in [([i for i in range(n) if i not in nodes], MUTED, 3.1),
                               (nodes, GREEN, 14), ([106,82], GREEN, 29)]:
        ax.scatter(*zip(*(pos[i] for i in group)), c=color, s=size,
                   linewidths=.25, edgecolors="white", zorder=4)


def filtration(ax, bx, core, bars, end):
    levels = sorted(set(map(abs, core.values())))
    old_x, old_y, new_x, new_y = [], [], [], []
    for i, t in enumerate(levels, 1):
        for j, birth in enumerate(levels, 1):
            if birth < t:
                old_x.append(i)
                old_y.append(j)
            elif birth == t:
                new_x.append(i)
                new_y.append(j)
    ax.scatter(old_x, old_y, s=16, marker="s", c=PALE, linewidths=0)
    ax.scatter(new_x, new_y, s=20, marker="s", c=GREEN, linewidths=0)
    key(ax, [("Retained", PALE, "s"), ("New", GREEN, "s")])
    ax.set(xlim=(.3,19.7), ylim=(.2,19.8), xticks=[1,5,10,15,19], yticks=[1,5,10,15,19],
           xlabel="Core filtration step", ylabel="Edge entry rank")
    key(bx, [("idopNetwork", MUTED, "s"), ("idop-glmy", GREEN, "s")])
    for bars_i, shift, color in zip(bars, [.11,-.11],[MUTED,GREEN]):
        for j, (birth, death) in enumerate(zip(bars_i.birth, bars_i.death)):
            y = 4-j+shift
            stop = min(end, death)
            bx.plot([birth, stop],[y, y], c=color, lw=1.8, solid_capstyle="butt")
            bx.plot(birth, y, "o", ms=3.6, c=color, mew=0)
            if np.isinf(death):
                bx.plot(end, y, ">", ms=4.6, c=color, mew=0)
    bx.set(xlim=(-.04,end*1.03), ylim=(.48,4.52), xticks=[0,.5,1,1.5,2,2.5],
           yticks=[1,2,3,4], yticklabels=["4","3","2","1"],
           xlabel="Absolute edge weight", ylabel="Interval")


def speeds(ax, bx, cx):
    raw = pd.read_csv(data/"times.csv")
    runs = raw[raw.dataset.isin(PRIMARY)]
    heap = pd.read_csv(data/"memory.csv")
    grid(ax)
    key(ax, [("Through H₁", BLUE, "o"), ("Through H₂", GREEN, "s")])
    for d, x, color, marker in [(1,-.11,BLUE,"o"),(2,.11,GREEN,"s")]:
        sample = runs[runs.max_dim == d]
        total = sample.groupby(["rep","method"]).from_edges_ns.sum().unstack()[METHODS]/1e6
        for i, name in enumerate(METHODS):
            a, mid, b = total[name].quantile([.25,.5,.75])
            ax.plot([i+x,i+x],[a,b],lw=1.2,c=color,marker="_",ms=6.6,mew=.8)
            ax.plot(i+x,mid,marker=marker,ms=4.5,mew=0,color=color)
    ax.set_yscale("log")
    ax.set(xlim=(-.5,2.5),ylim=(13,3400),xticks=range(3),xticklabels=LABELS,
           yticks=[20,50,100,250,500,1000,2500],yticklabels=["20","50","100","250","500","1,000","2,500"],
           ylabel="Time (ms)")
    ax.yaxis.set_minor_locator(NullLocator())
    peaks = heap[heap.dataset.isin(PRIMARY) & (heap.max_dim == 2)]
    values = peaks.groupby("method").peak_traced_bytes.max()[METHODS]/1024
    grid(bx)
    bx.bar(range(3), values, color=[MUTED,MUTED,GREEN], width=.56)
    bx.set(xlim=(-.5,2.5),ylim=(0,605),yticks=[0,150,300,450,600],
           xticks=range(3), xticklabels=LABELS, ylabel="Peak allocation (KiB)")
    keys = ["dataset","network","view","max_dim"]
    med = runs[runs.max_dim==2].groupby(keys+["method"]).from_edges_ns.median().unstack()
    med = med.reset_index().merge(pd.read_csv(data/"agreement.csv"),on=keys,validate="1:1")
    ratio = med.PathHomFast/med.TwoSteps
    grid(cx)
    cx.set_xscale("log")
    cx.set_yscale("log")
    cx.set(xlim=(.8,260),ylim=(.05,420),xticks=[1,3,10,30,100,200],
           xticklabels=["1","3","10","30","100","200"],yticks=[.1,1,10,100],
           yticklabels=["0.1","1","10","100"],xlabel="Directed edges",
           ylabel="Speedup (×)")
    cx.xaxis.set_minor_locator(NullLocator())
    cx.yaxis.set_minor_locator(NullLocator())
    cx.axhline(1, lw=.8, color=GRAY, dashes=(4,3))
    cx.scatter(med.edges, ratio, c=np.where(ratio>1,GREEN,BLUE), s=20,
               linewidths=.4, edgecolors="white",alpha=.85,zorder=4)
    key(cx,[("idop-glmy faster",GREEN,"o"),("PathHomFast faster",BLUE,"o")])


def motif(ax, counts, last, edges):
    blank(ax)
    key(ax, [("Positive", GREEN, "s"), ("Negative", PEACH, "s")])
    xy={106:(15,83),82:(68,108),119:(133,108),53:(186,83),115:(100,62)}
    arrows(ax, xy, {p:edges[p] for p in last.paths}, xy)
    for x, label, count in zip([32,100,168], ["All","Positive","Negative"], counts):
        ax.text(x,32,str(count),weight="bold",fontsize=11,color=GREEN if count else GRAY,
                ha="center",va="center")
        ax.text(x,15,label,ha="center",va="center",fontsize=7.5)
    ax.plot([0,WIDTH],[46,46],color=LINE,lw=.85)


def build():
    n, edges, nodes, core, bars, counts, last = example()
    total_width, total_height = 522, 750
    fig=plt.figure(figsize=(7.25, total_height/72))
    headings = ["Full network","Directed 2-core","Incremental edge entry",
                "H₁ barcodes","Batch runtime","Peak memory through H₂",
                "Speedup through H₂","H₁ features by edge set"]
    layout = fig.add_gridspec(4, 2, left=44/total_width, right=505/total_width,
                              bottom=37/total_height, top=712/total_height,
                              wspace=59/WIDTH, hspace=61/HEIGHT)
    axes=[]
    for i, name in enumerate(headings):
        ax = fig.add_subplot(layout[i//2, i%2])
        axes.append(ax)
        ax.text(-.164,1.16, "abcdefgh"[i], fontsize=10.5, weight="bold",
                ha="left",va="baseline",transform=ax.transAxes)
        ax.text(-.074,1.16, name, fontsize=9, weight="bold",
                ha="left",va="baseline",transform=ax.transAxes)
    networks(*axes[:2],n,edges,nodes,core)
    filtration(*axes[2:4],core,bars,max(map(abs,edges.values())))
    speeds(*axes[4:7])
    motif(axes[7],counts,last,edges)
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", type=Path, nargs="?", default=Path("performance"))
    cli.add_argument("--print-files", action="store_true", help="Also export editable SVG and 600 dpi TIFF")
    cli.add_argument("--layout-report", type=Path, help="Optional author QA using audit_panel_alignment")
    opts = cli.parse_args()
    fig = build()
    if opts.layout_report:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, panel_ids=list("abcdefgh"),
                                           json_out=opts.layout_report, require_panel_labels=True, strict=True)
    with opts.prefix.with_suffix(".png").open("xb") as handle:
        fig.savefig(handle, format="png", dpi=350)
    with opts.prefix.with_suffix(".pdf").open("xb") as handle:
        fig.savefig(handle, format="pdf")
    if opts.print_files:
        with opts.prefix.with_suffix(".svg").open("xb") as handle:
            fig.savefig(handle, format="svg")
        with opts.prefix.with_suffix(".tiff").open("xb") as handle:
            fig.savefig(handle, format="tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
