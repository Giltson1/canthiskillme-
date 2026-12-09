"""Deeper evaluation of A (species -> lookup) vs. B (direct binary) from saved predictions.

Needs no GPU: reads runs/<target>_seed<N>/{test_preds.csv,val_preds.csv} as written by
src/train.py, and pairs A and B runs that share a seed. Writes to --out:

  eval_per_seed.csv       one row per seed with every number below
  eval_summary.md         the same, readable (mean +/- std across seeds when >1 seed)
  eval_missed_species.csv poisonous test species: recall A vs. B, and what A called the misses
  fig_pr_curve.png/.pdf   precision-recall curves on the test set, A vs. B, with operating points

What is computed (test set unless noted):
  1. Default operating points: A = argmax species -> lookup, B = argmax (p >= 0.5).
  2. Precision-recall curves and average precision. A's score is p_poisonous = summed softmax
     over the 14 poisonous species; B's is its poisonous probability.
  3. Matched comparisons: A's best recall at precision >= B's precision, and B's best recall at
     precision >= A's precision (thresholds swept on the test set: upper bounds, "oracle").
  4. Threshold experiment (fair, no test peeking): lower B's threshold on the validation set until
     its val recall matches A's val recall, then apply that threshold to the test set.
  5. Paired tests on the same images: exact McNemar on poisonous images (caught by one model
     only) and on all images (correct by one model only); bootstrap 95% CI of the recall and
     precision differences, resampling observations (gbifID) because photos of one mushroom
     are not independent.
  6. A's species mistakes: how many still land on the correct poisonous/edible side.

Run from the repo root:
    python src/evaluate.py --runs_dir runs --out figures
"""
import argparse
import glob
import math
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figures import COLORS, INK2, NAMES, plt, save  # noqa: E402  (shared style)


# ---------------------------------------------------------------- loading

def load_runs(runs_dir):
    runs = {}
    for folder in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        m = re.fullmatch(r"(species|binary)_seed(\d+)", os.path.basename(folder))
        test = os.path.join(folder, "test_preds.csv")
        val = os.path.join(folder, "val_preds.csv")
        if m and os.path.exists(test) and os.path.exists(val):
            runs[(m.group(1), int(m.group(2)))] = {"test": pd.read_csv(test), "val": pd.read_csv(val)}
    return runs


# ---------------------------------------------------------------- metrics

def point(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, fp, fn = int((y & pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum())
    return {"recall": tp / max(tp + fn, 1), "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "accuracy": float((y == pred).mean()), "tp": tp, "fp": fp, "fn": fn}


def pr_curve(y, score):
    """Precision and recall when flagging every image with score >= t, for each distinct t
    (descending). Returns thresholds, precision, recall."""
    y = np.asarray(y, bool)
    order = np.argsort(-np.asarray(score), kind="mergesort")
    s, ys = np.asarray(score)[order], y[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    last = np.r_[s[1:] != s[:-1], True]          # last index of each tied score
    return s[last], tp[last] / k[last], tp[last] / max(y.sum(), 1)


def average_precision(y, score):
    _, prec, rec = pr_curve(y, score)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def best_recall_at_precision(y, score, min_precision):
    t, prec, rec = pr_curve(y, score)
    ok = prec >= min_precision - 1e-12
    if not ok.any():
        return {"threshold": float("nan"), "recall": 0.0, "precision": float("nan")}
    i = np.flatnonzero(ok)[np.argmax(rec[ok])]
    return {"threshold": float(t[i]), "recall": float(rec[i]), "precision": float(prec[i])}


def threshold_for_recall(y, score, target_recall):
    """Highest threshold whose recall reaches target_recall."""
    t, _, rec = pr_curve(y, score)
    return float(t[np.flatnonzero(rec >= target_recall - 1e-12)[0]])


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for b vs. c discordant pairs (binomial, p = 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
            for i in range(k + 1)]
    return min(1.0, 2 * sum(math.exp(v) for v in logs))


def cluster_bootstrap(df, n_boot=2000, seed=0):
    """95% CI of recall and precision differences (A - B), resampling observations (gbifID)."""
    y = df["poisonous"].astype(bool)
    a, b = df["pred_A"].astype(bool), df["pred_B"].astype(bool)
    per_obs = pd.DataFrame({"g": df["gbifID"], "pos": y, "a_tp": y & a, "b_tp": y & b,
                            "a_flag": a, "b_flag": b}).groupby("g").sum().to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_obs), size=(n_boot, len(per_obs)))
    s = per_obs[idx].sum(axis=1)                      # n_boot x 5
    pos, a_tp, b_tp, a_flag, b_flag = s.T
    d_rec = (a_tp - b_tp) / pos
    d_prec = a_tp / a_flag - b_tp / b_flag
    return np.percentile(d_rec, [2.5, 97.5]), np.percentile(d_prec, [2.5, 97.5])


# ---------------------------------------------------------------- per-seed analysis

def analyse_seed(A, B, seed):
    ta, tb = A["test"], B["test"]
    test = ta[["image_path", "gbifID", "scientificName", "genus", "poisonous", "p_poisonous",
               "pred_poisonous", "pred_species"]].rename(
        columns={"p_poisonous": "p_A", "pred_poisonous": "pred_A"}).merge(
        tb[["image_path", "p_poisonous", "pred_poisonous"]].rename(
            columns={"p_poisonous": "p_B", "pred_poisonous": "pred_B"}), on="image_path", validate="1:1")
    assert len(test) == len(ta) == len(tb), "A and B test sets differ"
    y = test["poisonous"].to_numpy(bool)
    r = {"seed": seed, "n_test": len(test), "n_poisonous": int(y.sum())}

    # 1. default operating points
    pa, pb = point(y, test["pred_A"]), point(y, test["pred_B"])
    for name, p in (("A", pa), ("B", pb)):
        for k in ("recall", "precision", "accuracy", "tp", "fp", "fn"):
            r[f"{name}_{k}"] = p[k]

    # 2. PR curves
    r["A_ap"] = average_precision(y, test["p_A"])
    r["B_ap"] = average_precision(y, test["p_B"])

    # 3. matched comparisons (oracle thresholds on test)
    m = best_recall_at_precision(y, test["p_A"], pb["precision"])
    r["A_recall_at_B_precision"], r["A_threshold_at_B_precision"] = m["recall"], m["threshold"]
    m = best_recall_at_precision(y, test["p_B"], pa["precision"])
    r["B_recall_at_A_precision"], r["B_threshold_at_A_precision"] = m["recall"], m["threshold"]

    # 4. threshold experiment: pick B's threshold on validation to match A's validation recall
    va, vb = A["val"], B["val"].set_index("image_path").loc[A["val"]["image_path"]].reset_index()
    yv = va["poisonous"].to_numpy(bool)
    a_val_recall = point(yv, va["pred_poisonous"])["recall"]
    t = threshold_for_recall(yv, vb["p_poisonous"].to_numpy(), a_val_recall)
    pt = point(y, test["p_B"] >= t)
    r.update({"A_val_recall": a_val_recall, "B_val_threshold": t,
              "B_lowered_recall": pt["recall"], "B_lowered_precision": pt["precision"],
              "B_lowered_accuracy": pt["accuracy"], "B_lowered_fp": pt["fp"]})

    # 5. paired tests
    a_ok, b_ok = test["pred_A"].to_numpy(bool), test["pred_B"].to_numpy(bool)
    r["caught_A_only"] = int((y & a_ok & ~b_ok).sum())
    r["caught_B_only"] = int((y & ~a_ok & b_ok).sum())
    r["caught_both"] = int((y & a_ok & b_ok).sum())
    r["caught_neither"] = int((y & ~a_ok & ~b_ok).sum())
    r["mcnemar_p_recall"] = mcnemar_exact(r["caught_A_only"], r["caught_B_only"])
    a_corr, b_corr = a_ok == y, b_ok == y
    r["correct_A_only"] = int((a_corr & ~b_corr).sum())
    r["correct_B_only"] = int((~a_corr & b_corr).sum())
    r["mcnemar_p_accuracy"] = mcnemar_exact(r["correct_A_only"], r["correct_B_only"])
    (r["recall_diff_lo"], r["recall_diff_hi"]), (r["precision_diff_lo"], r["precision_diff_hi"]) = \
        cluster_bootstrap(test, seed=seed)

    # 6. A's species mistakes
    wrong = test["pred_species"] != test["scientificName"]
    pred_genus = test["pred_species"].str.split().str[0]
    r["A_species_top1"] = float((~wrong).mean())
    r["A_species_wrong"] = int(wrong.sum())
    r["A_wrong_same_side"] = float((test.loc[wrong, "pred_A"] == test.loc[wrong, "poisonous"]).mean())
    r["A_wrong_same_genus"] = float((pred_genus[wrong] == test.loc[wrong, "genus"]).mean())
    wp = wrong & y
    r["A_poisonous_wrong_species"] = int(wp.sum())
    r["A_poisonous_wrong_species_still_caught"] = int((wp & a_ok).sum())

    # per-species detail (poisonous species only)
    rows = []
    for sp, g in test[y].groupby("scientificName"):
        miss = g[~g["pred_A"].astype(bool)]
        top = miss["pred_species"].value_counts().head(3)
        rows.append({"seed": seed, "species": sp, "genus": g["genus"].iloc[0], "n_test": len(g),
                     "recall_A": g["pred_A"].mean(), "recall_B": g["pred_B"].mean(),
                     "A_exact_species": (g["pred_species"] == sp).mean(),
                     "A_misses_called": "; ".join(f"{s} ({n})" for s, n in top.items())})
    return r, test, pd.DataFrame(rows)


# ---------------------------------------------------------------- outputs

def fig_pr(results, tests, out):
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    multi = len(tests) > 1
    for i, (r, test) in enumerate(zip(results, tests)):
        y = test["poisonous"].to_numpy(bool)
        for key, target in (("A", "species"), ("B", "binary")):
            _, prec, rec = pr_curve(y, test[f"p_{key}"])
            ax.plot(np.r_[0, rec], np.r_[1, prec], color=COLORS[target], linewidth=2,
                    alpha=0.6 if multi else 1, label=f"{NAMES[target]} (AP {r[f'{key}_ap']:.2f})"
                    if i == 0 and not multi else (NAMES[target] if i == 0 else None))
            ax.plot(r[f"{key}_recall"], r[f"{key}_precision"], "o", markersize=8, color=COLORS[target],
                    markeredgecolor="white", markeredgewidth=2, zorder=5)
        ax.plot(r["B_lowered_recall"], r["B_lowered_precision"], "s", markersize=8, markerfacecolor="white",
                markeredgecolor=COLORS["binary"], markeredgewidth=2, zorder=5,
                label="B, threshold lowered on val\nto match A's recall" if i == 0 else None)
    prev = results[0]["n_poisonous"] / results[0]["n_test"]
    ax.axhline(prev, color=INK2, linewidth=1, linestyle="--")
    ax.text(0.02, prev + 0.015, f"Flag everything (precision {prev:.2f})", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (poisonous caught)")
    ax.set_ylabel("Precision (flags that are right)")
    ax.grid(True, axis="both")
    note = f"{len(tests)} seeds" if multi else "seed 0"
    ax.set_title(f"Precision-recall, test set ({note})", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), fontsize=7.5)
    ax.text(1.0, -0.16, "Filled dot = default\ndecision rule", fontsize=7.5, color=INK2,
            transform=ax.transAxes, ha="right", va="top")
    save(fig, out, "fig_pr_curve")


def fmt(series, digits=3):
    s = pd.Series(series, dtype=float)
    if len(s) > 1:
        return f"{s.mean():.{digits}f} ± {s.std():.{digits}f}"
    return f"{s.iloc[0]:.{digits}f}"


def summary_md(df, species_df, out):
    n = len(df)
    L = [f"# Evaluation: A (species → lookup) vs. B (direct binary)",
         "",
         f"Seeds: {', '.join(str(s) for s in df['seed'])}. Test set: {df['n_test'].iloc[0]:,} images, "
         f"{df['n_poisonous'].iloc[0]} poisonous." + (" Values are mean ± std over seeds." if n > 1 else ""),
         "",
         "## Default decision rules",
         "| | Recall | Precision | Accuracy | Average precision |", "|---|---|---|---|---|",
         f"| A: species → lookup | {fmt(df.A_recall)} | {fmt(df.A_precision)} | {fmt(df.A_accuracy)} | {fmt(df.A_ap)} |",
         f"| B: direct binary | {fmt(df.B_recall)} | {fmt(df.B_precision)} | {fmt(df.B_accuracy)} | {fmt(df.B_ap)} |",
         "",
         "## Matched comparisons (thresholds swept on the test set, so these are upper bounds)",
         f"- A's best recall at B's precision: **{fmt(df.A_recall_at_B_precision)}** (B: {fmt(df.B_recall)})",
         f"- B's best recall at A's precision: **{fmt(df.B_recall_at_A_precision)}** (A: {fmt(df.A_recall)})",
         "",
         "## Threshold experiment (B's threshold chosen on validation to match A's validation recall)",
         f"- B threshold: {fmt(df.B_val_threshold)} (default 0.5); A's validation recall: {fmt(df.A_val_recall)}",
         f"- B on test: recall **{fmt(df.B_lowered_recall)}**, precision **{fmt(df.B_lowered_precision)}**, "
         f"accuracy {fmt(df.B_lowered_accuracy)}, false alarms {fmt(df.B_lowered_fp, 0)}",
         f"- A on test, for comparison: recall {fmt(df.A_recall)}, precision {fmt(df.A_precision)}, "
         f"false alarms {fmt(df.A_fp, 0)}",
         "",
         "## Paired tests (same test images)",
         "| Seed | Caught by A only | Caught by B only | McNemar p (recall) | Correct A only | Correct B only "
         "| McNemar p (accuracy) | Recall diff A−B, 95% CI | Precision diff A−B, 95% CI |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples(index=False):
        L.append(f"| {r.seed} | {r.caught_A_only} | {r.caught_B_only} | {r.mcnemar_p_recall:.2g} | "
                 f"{r.correct_A_only} | {r.correct_B_only} | {r.mcnemar_p_accuracy:.2g} | "
                 f"{r.A_recall - r.B_recall:+.3f} [{r.recall_diff_lo:+.3f}, {r.recall_diff_hi:+.3f}] | "
                 f"{r.A_precision - r.B_precision:+.3f} [{r.precision_diff_lo:+.3f}, {r.precision_diff_hi:+.3f}] |")
    L += ["CIs resample observations (gbifID), not single images.",
          "",
          "## A's species mistakes",
          f"- Species top-1: {fmt(df.A_species_top1)}; wrong species on {fmt(df.A_species_wrong, 0)} test images",
          f"- Wrong-species predictions still on the correct poisonous/edible side: **{fmt(df.A_wrong_same_side)}**",
          f"- Wrong-species predictions in the correct genus: {fmt(df.A_wrong_same_genus)}",
          f"- Poisonous images given the wrong species: {fmt(df.A_poisonous_wrong_species, 0)}, of which still "
          f"flagged poisonous (called another poisonous species): {fmt(df.A_poisonous_wrong_species_still_caught, 0)}",
          "",
          "## Poisonous species, test set (mean over seeds)",
          "| Species | Genus | n | Recall A | Recall B | A exact species | A's misses called (seed " +
          f"{species_df['seed'].min()}) |", "|---|---|---|---|---|---|---|"]
    agg = species_df.groupby(["species", "genus", "n_test"], as_index=False)[
        ["recall_A", "recall_B", "A_exact_species"]].mean().sort_values("n_test", ascending=False)
    first = species_df[species_df["seed"] == species_df["seed"].min()].set_index("species")["A_misses_called"]
    for _, s in agg.iterrows():
        L.append(f"| {s.species} | {s.genus} | {s.n_test} | {s.recall_A:.2f} | {s.recall_B:.2f} | "
                 f"{s.A_exact_species:.2f} | {first.get(s.species, '')} |")
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "eval_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    runs = load_runs(args.runs_dir)
    seeds = sorted(s for (t, s) in runs if t == "species" and ("binary", s) in runs)
    print(f"Found {len(runs)} runs; paired seeds: {seeds}")
    if not seeds:
        print("Need at least one seed with both species_seedN and binary_seedN.")
        return
    results, tests, species = [], [], []
    for s in seeds:
        r, test, sp = analyse_seed(runs[("species", s)], runs[("binary", s)], s)
        results.append(r)
        tests.append(test)
        species.append(sp)
    df = pd.DataFrame(results)
    species_df = pd.concat(species, ignore_index=True)
    df.to_csv(os.path.join(args.out, "eval_per_seed.csv"), index=False)
    species_df.to_csv(os.path.join(args.out, "eval_missed_species.csv"), index=False)
    fig_pr(results, tests, args.out)
    sys.stdout.reconfigure(encoding="utf-8")
    print(summary_md(df, species_df, args.out))


if __name__ == "__main__":
    main()
