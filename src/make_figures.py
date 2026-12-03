"""Make the report/poster figures and results table from finished training runs.

Reads every run folder named <target>_seed<N> under --runs_dir (as written by src/train.py)
and writes to --out:

  fig_results.png/.pdf      test recall / precision / accuracy: baseline vs. A vs. B
                            (mean over seeds, error bar = std when >1 seed)        <- main figure
  fig_curves.png/.pdf       validation poisonous recall and precision per epoch, A vs. B
  fig_genus_recall.png/.pdf test recall on poisonous images per genus, A vs. B
  fig_dataset.png/.pdf      poisonous vs. edible images per genus (needs no runs)
  results_table.csv / .md   the numbers behind the figures (per run and mean ± std)

Works with any number of seeds, and with only some runs finished (missing models are left
out). Run from the repo root:
    python src/make_figures.py --runs_dir /content/drive/MyDrive/cs445_mushrooms/runs --out figures
"""
import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Colours (validated categorical slots 1-2; baseline / edible as neutral grey)
COLORS = {"baseline": "#9c9c9c", "species": "#257de0", "binary": "#f47230"}
NAMES = {"baseline": "Baseline (always edible)", "species": "A: species, then lookup",
         "binary": "B: direct binary"}
POISON, EDIBLE = "#6a4ce2", "#d9d9d9"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METRICS = [("recall", "Recall\n(poisonous caught)"), ("precision", "Precision\n(flags that are right)"),
           ("accuracy", "Accuracy\n(all images)")]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".png"))


def load_runs(runs_dir):
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "metrics.json"))):
        folder = os.path.dirname(path)
        m = re.fullmatch(r"(species|binary)_seed(\d+)", os.path.basename(folder))
        if not m:
            continue
        with open(path) as f:
            metrics = json.load(f)
        runs.append({"target": m.group(1), "seed": int(m.group(2)), "dir": folder, "metrics": metrics,
                     "log": pd.read_csv(os.path.join(folder, "log.csv")),
                     "test": pd.read_csv(os.path.join(folder, "test_preds.csv"))})
    return runs


def results_table(runs, out):
    rows = []
    for r in runs:
        t = r["metrics"]["test"]
        rows.append({"model": r["target"], "seed": r["seed"], "best_epoch": r["metrics"]["best_epoch"] + 1,
                     "recall": t["recall"], "precision": t["precision"], "accuracy": t["accuracy"],
                     "f1": t["f1"], "tp": t["tp"], "fp": t["fp"], "fn": t["fn"], "tn": t["tn"],
                     "species_top1": t.get("species_top1", np.nan),
                     "train_minutes": r["metrics"]["train_minutes"]})
    b = runs[0]["metrics"]["test_baseline_always_edible"]
    rows.append({"model": "baseline", "seed": np.nan, "recall": 0.0, "precision": np.nan,
                 "accuracy": b["accuracy"], "f1": 0.0, "tp": 0, "fp": 0, "fn": b["fn"], "tn": b["tn"]})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(os.path.join(out, "results_table.csv"), index=False)

    cols = ["recall", "precision", "accuracy", "species_top1"]
    agg = per_run.groupby("model", sort=False)[cols].agg(["mean", "std", "count"])
    lines = ["| Model | Runs | Recall (poisonous) | Precision (poisonous) | Accuracy | Species top-1 |",
             "|---|---|---|---|---|---|"]
    for model in [m for m in ("baseline", "species", "binary") if m in agg.index]:
        cells = []
        for c in cols:
            mean, std, n = agg.loc[model, (c, "mean")], agg.loc[model, (c, "std")], agg.loc[model, (c, "count")]
            if n == 0 or np.isnan(mean):
                cells.append("-")
            elif n > 1:
                cells.append(f"{mean:.3f} +/- {std:.3f}")
            else:
                cells.append(f"{mean:.3f}")
        n_runs = int(agg.loc[model, ("accuracy", "count")]) if model != "baseline" else "-"
        lines.append(f"| {NAMES[model]} | {n_runs} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    with open(os.path.join(out, "results_table.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    return per_run


def fig_results(per_run, out):
    models = [m for m in ("baseline", "species", "binary") if m in set(per_run["model"])]
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = np.arange(len(METRICS))
    for i, model in enumerate(models):
        sub = per_run[per_run["model"] == model]
        means = [sub[k].mean() for k, _ in METRICS]
        stds = [sub[k].std() if len(sub) > 1 else 0 for k, _ in METRICS]
        pos = x + (i - (len(models) - 1) / 2) * width
        heights = [0 if np.isnan(v) else v for v in means]
        stds = [0 if not s or np.isnan(s) else s for s in stds]
        ax.bar(pos, heights, width * 0.92, color=COLORS[model], label=NAMES[model],
               yerr=stds if len(sub) > 1 else None, ecolor=INK2,
               error_kw={"elinewidth": 0.8, "capsize": 2})
        for p, v, s in zip(pos, means, stds):
            label = "n/a" if np.isnan(v) else f"{v:.2f}"
            ax.text(p, (0 if np.isnan(v) else v) + (s or 0) + 0.015, label, ha="center", va="bottom",
                    fontsize=7.5, color=INK)
    ax.set_xticks(x, [lbl for _, lbl in METRICS])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Test set score")
    n_seeds = per_run[per_run["model"] != "baseline"].groupby("model").size()
    seed_note = (f"mean ± std over {n_seeds.max()} seeds" if n_seeds.max() > 1 else "one run, seed 0")
    ax.set_title(f"Poisonous-mushroom detection, test set ({seed_note})", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=len(models), fontsize=8)
    save(fig, out, "fig_results")


def fig_curves(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharex=True)
    for ax, (col, title) in zip(axes, [("val_recall", "Validation recall (poisonous)"),
                                       ("val_precision", "Validation precision (poisonous)")]):
        for target in ("species", "binary"):
            target_runs = [r for r in runs if r["target"] == target]
            for j, r in enumerate(target_runs):
                log = r["log"]
                ax.plot(log["epoch"] + 1, log[col], color=COLORS[target], linewidth=2,
                        alpha=1 if len(target_runs) == 1 else 0.7,
                        label=NAMES[target] if j == 0 else None)
                best = r["metrics"]["best_epoch"]
                ax.plot(best + 1, log.loc[log["epoch"] == best, col].iloc[0], "o", markersize=6,
                        color=COLORS[target], markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 1.02)
        ax.grid(True, axis="both")
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 0), ncol=2, fontsize=8)
    fig.text(0.62, -0.035, "Dot = epoch kept (lowest validation loss)", fontsize=7.5, color=INK2)
    save(fig, out, "fig_curves")


def fig_genus_recall(runs, out):
    rows = []
    for r in runs:
        pois = r["test"][r["test"]["poisonous"] == 1]
        for genus, g in pois.groupby("genus"):
            rows.append({"target": r["target"], "seed": r["seed"], "genus": genus,
                         "recall": g["pred_poisonous"].mean(), "n": len(g)})
    df = pd.DataFrame(rows)
    if df.empty:
        return
    genera = (df.groupby("genus")["n"].first().sort_values(ascending=False)).index.tolist()
    targets = [t for t in ("species", "binary") if t in set(df["target"])]
    width = 0.8 / len(targets)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    x = np.arange(len(genera))
    for i, t in enumerate(targets):
        g = df[df["target"] == t].groupby("genus")["recall"].agg(["mean", "std", "count"]).reindex(genera)
        pos = x + (i - (len(targets) - 1) / 2) * width
        err = g["std"].fillna(0).where(g["count"] > 1, 0)
        ax.bar(pos, g["mean"], width * 0.92, color=COLORS[t], label=NAMES[t],
               yerr=err if (g["count"] > 1).any() else None, ecolor=INK2,
               error_kw={"elinewidth": 0.8, "capsize": 2})
        for p, v, s in zip(pos, g["mean"], err):
            ax.text(p, v + s + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    counts = df.groupby("genus")["n"].first()
    ax.set_xticks(x, [f"{gname}\nn = {counts[gname]}" for gname in genera])
    ax.set_xlabel("Genus (n = poisonous test images)")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Recall on poisonous test images")
    ax.set_title("Which poisonous mushrooms get caught, by genus (test set)", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=len(targets), fontsize=8)
    save(fig, out, "fig_genus_recall")


def fig_dataset(split_path, out):
    split = pd.read_csv(split_path)
    g = split.groupby("genus")["poisonous"].agg(["sum", "size"]).sort_values("size")
    sp = split.drop_duplicates("scientificName").groupby("genus")["poisonous"].agg(["sum", "size"])
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    y = np.arange(len(g))
    ax.barh(y, g["size"] - g["sum"], color=EDIBLE, label="Not poisonous", height=0.62)
    ax.barh(y, g["sum"], left=g["size"] - g["sum"], color=POISON, label="Poisonous", height=0.62)
    for yi, (genus, row) in zip(y, g.iterrows()):
        share = row["sum"] / row["size"]
        ax.text(row["size"] + 120, yi, f"{share:.0%} poisonous  ({int(sp.loc[genus, 'sum'])}/"
                f"{int(sp.loc[genus, 'size'])} species)", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, g.index)
    ax.set_xlabel("Images")
    ax.set_xlim(0, g["size"].max() * 1.45)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    total_p = split["poisonous"].sum()
    ax.set_title(f"DF20-Mini: {len(split):,} images, {total_p:,} poisonous ({total_p / len(split):.1%})",
                 loc="left")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, out, "fig_dataset")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out", default="figures")
    p.add_argument("--split", default=os.path.join("splits", "split.csv"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    fig_dataset(args.split, args.out)
    runs = load_runs(args.runs_dir)
    print(f"Found {len(runs)} finished runs: " + ", ".join(f"{r['target']}_seed{r['seed']}" for r in runs))
    if not runs:
        print("No finished runs yet - only the dataset figure was made.")
        return
    per_run = results_table(runs, args.out)
    fig_results(per_run, args.out)
    fig_curves(runs, args.out)
    fig_genus_recall(runs, args.out)


if __name__ == "__main__":
    main()
