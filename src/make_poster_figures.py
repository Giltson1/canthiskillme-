"""Poster versions of the figures: vector SVG, sized in real poster inches, in the poster's
"autumn woodland" style (Calibri type: Corbel's old-style numerals read badly in charts; blue A / burnt-orange B, validated for colour-blind separation
together with direct A/B labels).

Reads the same run folders as make_figures.py / evaluate.py and writes to --out
(default poster/figs):
  p_dataset.svg   poisonous vs. not, images per genus
  p_results.svg   test recall / precision / accuracy, baseline vs. A vs. B (mean +/- std)   <- main
  p_genus.svg     recall on poisonous test images by genus
  p_pr.svg        precision-recall curves, all seeds (small, secondary)

Run from the repo root:
    python src/make_poster_figures.py --runs_dir runs --out poster/figs
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402
import make_figures as mf  # noqa: E402

plt, np, pd = mf.plt, mf.np, mf.pd

# Poster palette (must match poster/poster.html)
C = {"species": "#2b6cb0", "binary": "#c9602f", "baseline": "#b0a898"}
POISON, EDIBLE = "#7a3b69", "#e3dccd"
INK, INK2, GRID, AXIS = "#2d2620", "#6b5d50", "#ece4d8", "#cbbfae"
SHORT = {"baseline": "Always 'edible'", "species": "A: species first", "binary": "B: direct"}

BASE = 20
plt.rcParams.update({
    "font.family": ["Calibri", "Corbel", "DejaVu Sans"], "font.size": BASE, "axes.titlesize": BASE,
    "axes.labelsize": BASE, "xtick.labelsize": BASE - 1, "ytick.labelsize": BASE - 2,
    "legend.fontsize": BASE - 2, "svg.fonttype": "none", "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 1.2, "grid.color": GRID, "grid.linewidth": 1.0,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 8, "ytick.major.pad": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.06, "savefig.transparent": True,
})


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".svg"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".svg"))


def p_dataset(split_path, out):
    split = pd.read_csv(split_path)
    g = split.groupby("genus")["poisonous"].agg(["sum", "size"]).sort_values("size")
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    y = np.arange(len(g))
    ax.barh(y, g["size"] - g["sum"], color=EDIBLE, height=0.7, label="Edible / not poisonous")
    ax.barh(y, g["sum"], left=g["size"] - g["sum"], color=POISON, height=0.7, label="Poisonous")
    for yi, (_, row) in zip(y, g.iterrows()):
        ax.text(row["size"] + 180, yi, f"{row['sum'] / row['size']:.0%} poisonous", va="center",
                fontsize=BASE - 3, color=INK2)
    ax.set_yticks(y, g.index)
    ax.tick_params(axis="y", labelsize=BASE - 1, labelcolor=INK)
    ax.set_xlim(0, g["size"].max() * 1.32)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
    ax.set_xlabel("Photos")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower right", fontsize=BASE - 3, handlelength=1.0)
    save(fig, out, "p_dataset")


def p_results(per_run, out):
    models = ["baseline", "species", "binary"]
    metrics = [("recall", "Recall\npoisonous\nphotos caught"), ("precision", "Precision\nflags that\nwere right"),
               ("accuracy", "Accuracy\nall photos")]
    width = 0.27
    fig, ax = plt.subplots(figsize=(8.9, 4.9))
    x = np.arange(len(metrics))
    for i, model in enumerate(models):
        sub = per_run[per_run["model"] == model]
        for j, (k, _) in enumerate(metrics):
            v = sub[k].mean()
            s = sub[k].std() if len(sub) > 1 else 0
            pos = x[j] + (i - 1) * width
            if np.isnan(v):
                ax.text(pos, 0.02, "n/a", ha="center", va="bottom", fontsize=BASE - 4, color=INK2)
                continue
            ax.bar(pos, v, width * 0.86, color=C[model], yerr=s if s else None, ecolor=INK2,
                   error_kw={"elinewidth": 1.6, "capsize": 5})
            ax.text(pos, v + (s or 0) + 0.018, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=BASE + (2 if k == "recall" and model != "baseline" else -1),
                    fontweight="bold" if k == "recall" and model != "baseline" else "normal",
                    color=INK)
        # direct label under each bar group's first metric (recall) so identity is not colour-alone
    for i, model in enumerate(models):
        pos = x[0] + (i - 1) * width
        lab = {"baseline": "always\n'edible'", "species": "A", "binary": "B"}[model]
        if model == "baseline":
            continue
        ax.text(pos, 0.04, lab, ha="center", va="bottom", fontsize=BASE + 4, fontweight="bold", color="white")
    ax.set_xticks(x, [m for _, m in metrics])
    ax.tick_params(axis="x", labelsize=BASE, labelcolor=INK)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    handles = [plt.Rectangle((0, 0), 1, 1, color=C[m]) for m in models]
    ax.legend(handles, [SHORT[m] for m in models], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              fontsize=BASE - 2, handlelength=1.0, columnspacing=1.0)
    save(fig, out, "p_results")


def p_genus(runs, out):
    rows = []
    for r in runs:
        pois = r["test"][r["test"]["poisonous"] == 1]
        for genus, g in pois.groupby("genus"):
            rows.append({"target": r["target"], "genus": genus, "recall": g["pred_poisonous"].mean(),
                         "n": len(g)})
    df = pd.DataFrame(rows)
    genera = df.groupby("genus")["n"].first().sort_values(ascending=False).index.tolist()
    counts = df.groupby("genus")["n"].first()
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(genera))
    width = 0.38
    for i, t in enumerate(("species", "binary")):
        g = df[df["target"] == t].groupby("genus")["recall"].agg(["mean", "std"]).reindex(genera)
        pos = x + (i - 0.5) * width
        ax.bar(pos, g["mean"], width * 0.86, color=C[t], label=SHORT[t], yerr=g["std"], ecolor=INK2,
               error_kw={"elinewidth": 1.4, "capsize": 4})
        for p, v, s in zip(pos, g["mean"], g["std"]):
            ax.text(p, v + s + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=BASE - 4, color=INK)
    ax.set_xticks(x, [f"{gn}\n{counts[gn]} photos" for gn in genera])
    ax.tick_params(axis="x", labelsize=BASE - 3, labelcolor=INK)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Share caught")
    ax.legend(loc="upper right", fontsize=BASE - 2, handlelength=1.0)
    save(fig, out, "p_genus")


def p_pr(results, tests, out):
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for r, test in zip(results, tests):
        y = test["poisonous"].to_numpy(bool)
        for key, target in (("A", "species"), ("B", "binary")):
            _, prec, rec = ev.pr_curve(y, test[f"p_{key}"])
            ax.plot(np.r_[0, rec], np.r_[1, prec], color=C[target], linewidth=2.4, alpha=0.6)
    for r in results:
        for key, target in (("A", "species"), ("B", "binary")):
            ax.plot(r[f"{key}_recall"], r[f"{key}_precision"], "o", markersize=11, color=C[target],
                    markeredgecolor="white", markeredgewidth=2, zorder=5)
    ap_a = np.mean([r["A_ap"] for r in results])
    ap_b = np.mean([r["B_ap"] for r in results])
    ax.text(0.98, 0.97, f"A  (AP {ap_a:.2f})", color=C["species"], fontsize=BASE - 1, fontweight="bold",
            ha="right", va="top", transform=ax.transAxes)
    ax.text(0.30, 0.55, f"B  (AP {ap_b:.2f})", color=C["binary"], fontsize=BASE - 1, fontweight="bold",
            ha="center", va="center")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(labelsize=BASE - 4)
    ax.set_xlabel("Recall", fontsize=BASE - 2)
    ax.set_ylabel("Precision", fontsize=BASE - 2)
    ax.grid(True, axis="both")
    save(fig, out, "p_pr")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out", default=os.path.join("poster", "figs"))
    p.add_argument("--split", default=os.path.join("splits", "split.csv"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    p_dataset(args.split, args.out)
    runs = mf.load_runs(args.runs_dir)
    tmp = os.path.join(args.out, "_tables")
    os.makedirs(tmp, exist_ok=True)
    per_run = mf.results_table(runs, tmp)
    p_results(per_run, args.out)
    p_genus(runs, args.out)

    eruns = ev.load_runs(args.runs_dir)
    seeds = sorted(s for (t, s) in eruns if t == "species" and ("binary", s) in eruns)
    results, tests = [], []
    for s in seeds:
        r, test, _ = ev.analyse_seed(eruns[("species", s)], eruns[("binary", s)], s)
        results.append(r)
        tests.append(test)
    p_pr(results, tests, args.out)


if __name__ == "__main__":
    main()
