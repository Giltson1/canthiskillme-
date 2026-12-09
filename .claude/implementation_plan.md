# Implementation Plan: Species-Then-Poisonous vs. Direct Binary (DF20-Mini)

Source documents: `../../445_proposal.pdf` (two folders up from the repo), `README.md` (project plan).
Companion file: `notes.md` (decisions, results log, how to resume).

## Status (as of 2026-12-03)
**Checkpoint milestone: DONE.** Code, labels, split, one run of each model, figures, the 2-page report and the walkthrough script are all finished and pushed to GitHub (`main`, last commit `7cf33c0`).
**Next milestone: poster draft** (date not recorded yet; ask the user). See "Next session" below.

## Research question (fixed)
On DF20-Mini, does ResNet-18 trained on **species** (then predicted species → poisonous lookup) get higher **recall on poisonous** test images than the same ResNet-18 trained **poisonous vs. edible** directly? Also report precision (poisonous), overall accuracy, mean ± std over 3 seeds, vs. an "always edible" baseline.

## Checkpoint milestone (Thu 2026-12-03): completed
Requirements: ≤2-page PDF with both names, ≥1 preliminary-results figure, 5-min in-class partner walkthrough.

- [x] **Labels:** `src/make_labels.py` → `labels/poisonous_species.csv`. 182/182 species covered, 14 poisonous, 12.7% of images.
- [x] **Split:** `src/make_split.py` → `splits/split.csv`: 25,503 / 5,490 / 5,400 images, grouped by observation, leakage assert passes.
- [x] **Images:** streamed + resized on Colab (`src/preprocess.py`, notebook cell 3); cache `DF20M_256.tar` on Drive.
- [x] **Training code:** `src/train.py` (both targets, resume-safe, skips finished runs) + `notebooks/colab_run.ipynb`.
- [x] **Seed 0 runs of A and B** on Colab T4, 12 epochs, ~31 min each. Results in `notes.md`.
- [x] **Figures:** `src/make_figures.py` (notebook cell 7b) → fig_results, fig_genus_recall, fig_curves, fig_dataset + results_table.md/.csv.
- [x] **Report:** `reports/checkpoint_report.pdf` (2 pages) + `.docx`. Online source doc: https://claude.ai/artifact/1TQsWsKUBTXMTkES5bDDgG (its own PDF export is 5 pages; the 2-page PDF was made from the Word file after reformatting in Word).
- [x] **Walkthrough script:** `reports/walkthrough_script.md` (has blank lines for the partner's feedback).

## Next session: from checkpoint to poster
In order. Items 1–2 need Colab; the rest run locally from the saved prediction CSVs.

1. **Record the partner's feedback** from class (clear / confusing / suggestion) in `reports/walkthrough_script.md` and `notes.md`. Ask the user.
2. **Seeds 1 and 2 for A and B** (notebook cell 8; ~2 h total on T4). Then rerun cell 7b: figures switch to mean ± std automatically.
3. **Get the run outputs local:** copy `cs445_mushrooms/runs/*/{metrics.json,log.csv,test_preds.csv,val_preds.csv}` from Drive into `runs/` (gitignored) so analysis can run without Colab.
4. **Write `src/evaluate.py`** (no GPU), reading `runs/*/test_preds.csv`:
   - Precision–recall curves for A (`p_poisonous` = summed softmax over poisonous species) and B.
   - Recall at matched precision (e.g. at B's precision) → answers "is A better or just more trigger-happy?"
   - Most-missed poisonous species and what A predicted them as (A has `pred_species`).
   - Share of A's species mistakes that still land on the correct poisonous/edible side (backs a claim in the walkthrough script, currently marked as inferred).
   - Paired test of A vs B on the same test images (McNemar or bootstrap), per seed and pooled.
   - Optional: observation-level metrics (average probabilities over each `gbifID`'s images).
5. **Threshold experiment (Phase 5):** lower B's threshold (using val_preds to pick it) to match A's recall; report the precision cost.
6. **Poster:** question, split diagram, Figure 1 with error bars, per-genus recall, PR curve, look-alike example images, disclaimer.

## Facts from the data (checked)
- 36,393 images (train CSV 32,753 + public test CSV 3,640), 20,618 observations (`gbifID`), 6 genera.
- Genus image counts: Russula 11,370 · Mycena 10,361 · Amanita 5,370 · Agaricus 3,990 · Clitocybe 3,137 · Boletus 2,165.
- Class label = `scientificName` (182 classes, matches the DF20 paper). The `species` column is NaN for one class and merges two pairs.
- Image file name is column `image_path`; observation id is `gbifID`.
- Image archive `DF20M-images.tar.gz` is 13.4 GB of full-size photos (~33 KB each after resizing to 256 px).

## Method (as implemented; keep fixed for all runs)
- `torchvision` ResNet-18 IMAGENET1K_V1, `fc` → Linear(512, 182) for A or Linear(512, 2) for B; softmax cross-entropy for both, unweighted.
- 224 px; train aug RandomResizedCrop(scale 0.3–1) + flip + ColorJitter(b/c/s 0.2, no hue); eval Resize(256)+CenterCrop(224).
- AdamW backbone 1e-4 / head 1e-3, wd 1e-4, 1 warmup epoch + cosine, 12 epochs, batch 64, AMP, channels_last.
- Model selection: lowest validation loss. Seeds change init/shuffle/augmentation only; the split is fixed (seed 0).
- A's poisonous call = argmax species → lookup; A's `p_poisonous` = summed softmax over the 14 poisonous species. B's call = argmax.

## Repo layout (actual)
```
labels/poisonous_species.csv      # committed
splits/split.csv                  # committed
src/make_labels.py  src/make_split.py  src/preprocess.py  src/train.py  src/make_figures.py
notebooks/colab_run.ipynb         # cells 1-3 setup, 4 smoke test, 5-6 seed-0 runs, 7/7b results+figures, 8 seeds 1-2
reports/                          # checkpoint_report.pdf/.docx, walkthrough_script.md (committed)
data/ runs/ figures/ DF20M_256/   # gitignored (FungiCLEF CSVs, run outputs, figure output, images)
```

## Open questions
- Poster due date and format (size, template).
- Partner team's feedback from the 12/3 class.
- Whether to commit small run outputs (metrics/log/preds CSVs) for reproducibility; currently gitignored under `runs/`.
