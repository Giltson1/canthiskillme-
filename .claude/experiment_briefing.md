# Experiment & poster briefing: "Edible or deadly?"

Purpose: everything needed to explain, defend and answer questions about this project as if you ran it
yourself. Numbers here were read from `runs/*/metrics.json`, `figures/eval/eval_per_seed.csv` and
`figures/eval/eval_missed_species.csv` on 2026-12-09 (all 3 seeds finished). If runs are ever redone,
regenerate those files and update this briefing. Companion files: `notes.md` (decisions log, how to
resume), `implementation_plan.md` (original plan).

---------------------------------------------------------------------------------------------------
## 1. The project in one paragraph

CS 445 (Machine Learning, JMU, Fall 2026) poster project by **Ethan Gill and Joseph Kabesha**.
Question: on the DF20-Mini mushroom photo dataset, does a ResNet-18 trained to predict the **species**
(then look up whether that species is poisonous) catch more poisonous mushrooms than the **same**
ResNet-18 trained to predict **poisonous vs. edible directly**? Main metric: **recall on poisonous test
images**. Answer: **yes**. Model A (species first) caught **76.7%** of poisonous test photos vs.
**62.4%** for model B (direct), mean over 3 seeds, with about the **same number of false alarms (127 vs
127 per run)**. A was ahead in every seed, the gap is statistically significant in each seed, and A is
better across the whole precision-recall curve, not just at one threshold.

Why it matters: calling a poisonous mushroom edible is far worse than the reverse, so what you train
the model to predict matters. Why the answer was not obvious: species labels give the model much more
detail to learn from (182 classes), but direct training optimises the actual yes/no decision.

Course framing (from the assignment page): this is a "Comparison" experiment of the form "Does
changing X (training target) affect Y (poisonous recall) on dataset D (DF20-Mini), measured by M
(recall)?". Only one thing changes between A and B: the output layer and labels.

---------------------------------------------------------------------------------------------------
## 2. Literature (what is "published work" vs. ours)

The poster labels these as PUBLISHED WORK; every number on the poster is OUR result. We did not
quote any numbers from these papers (none were verified locally), so do not cite paper numbers
without checking the paper.

1. **Picek, Šulc, Matas, Jeppesen, Heilmann-Clausen, Læssøe & Frøslev (2022). Danish Fungi 2020 – Not
   just another image recognition dataset. WACV 2022.** doi:10.1109/WACV51458.2022.00334.
   Source of the dataset. DF20 is a large expert-labeled fungi photo set from the Danish Fungal Atlas;
   DF20-Mini is its small subset (182 species, 6 genera). The paper benchmarks species recognition.
2. **Picek, Šulc, Chamidullin & Matas (2023). Overview of FungiCLEF 2023: Fungi recognition beyond 1/0
   cost. CLEF 2023 Working Notes, CEUR-WS Vol. 3497.** A recognition challenge whose scoring penalises
   confusing a poisonous species for an edible one more than the reverse. Its metadata has a
   `poisonous` column per species: **our poisonous/edible labels come from it.**
3. **He, Zhang, Ren & Sun (2016). Deep residual learning for image recognition. CVPR 2016.**
   doi:10.1109/CVPR.2016.90. ResNet; we fine-tune the ImageNet-pretrained ResNet-18.
4. (In the proposal, not on the poster) Picek, Šulc & Matas (2024). Overview of FungiCLEF 2024. CLEF
   2024 Working Notes, CEUR-WS Vol. 3740.

Gap we address: these works recognise species (and FungiCLEF cares about poisonous confusions), but we
test directly whether training on species helps the yes/no safety decision compared with training on
that decision itself.

---------------------------------------------------------------------------------------------------
## 3. Data

- **DF20-Mini**: metadata CSVs `DF20M-train_metadata_PROD.csv` + `DF20M-public_test_metadata_PROD.csv`
  (both in repo root), combined: **36,393 images, 182 species, 6 genera, 20,618 observations**.
  An *observation* (`gbifID`) is one sighting of one mushroom, often with several photos.
- Images: `DF20M-images.tar.gz`, 13.4 GB of full-size photos from ptak.felk.cvut.cz. Too slow to decode
  every epoch on free Colab, so `src/preprocess.py` streams the archive once and resizes every image to
  **256 px on the short side** (EXIF rotation applied). Cache `DF20M_256.tar` (~1.2 GB) lives on Google
  Drive (`My Drive/cs445_mushrooms/`).
- Class label = `scientificName` (full name incl. author), 182 classes, matching the DF20 paper. The
  `species` column is NOT used: it is blank for *Clitocybe nitrophila* and merges two pairs of names
  (only 179 values).
- Images per genus: Russula 11,370 · Mycena 10,361 · Amanita 5,370 · Agaricus 3,990 · Clitocybe 3,137
  · Boletus 2,165.

### Poisonous labels (`src/make_labels.py` -> `labels/poisonous_species.csv`)
- From FungiCLEF 2023 train + val metadata (`poisonous` column), matched on `scientificName`.
  All 182 species covered, no conflicting labels (the script would have marked conflicts poisonous, the
  safer choice, and dropped unlabeled species; neither happened).
- **14 poisonous species = 4,608 images = 12.7%** of the data. Very uneven by genus (share of images
  poisonous): Amanita 48%, Agaricus 13%, Mycena 11%, Clitocybe 5%, Russula 1%, Boletus 0%.
- The 14 poisonous species: *Amanita muscaria, A. phalloides (death cap), A. pantherina, A. citrina,
  A. porphyria, A. virosa, A. gemmata; Mycena rosea, M. pura, M. diosma; Agaricus xanthodermus
  (yellow stainer), A. moelleri; Clitocybe rivulosa; Russula emetica (the sickener).*
- Labels are per species, taken as given from FungiCLEF; we did not judge toxicity ourselves.

### Split (`src/make_split.py` -> `splits/split.csv`, committed)
- **70 / 15 / 15 by observation**, done separately inside each species (shuffle that species'
  observations with seed 0; at least 1 observation in val and test). All photos of one observation go
  to the same split, so **no mushroom appears in both training and test** (asserted in code).
- Result: **train 25,503 / val 5,490 / test 5,400 images**. Every species is in every split; each split
  is ~13% poisonous. **Test: 680 poisonous, 4,720 edible.** Val: 722 poisonous.
- The split is fixed and shared by all runs. Training seeds change only weight init of the new layer,
  shuffling and augmentation.
- Baseline "always say edible" on test: accuracy 4,720/5,400 = **0.874**, recall 0. This is why accuracy
  alone is misleading and recall is the main metric.

---------------------------------------------------------------------------------------------------
## 4. Method (`src/train.py`, run on free Google Colab T4 via `notebooks/colab_run.ipynb`)

- **Model A (species first)**: ResNet-18 with `fc` -> Linear(512, 182). Poisonous decision = take the
  argmax species and look it up in the label table. A's poisonous *score* (for PR curves) = sum of its
  softmax probabilities over the 14 poisonous species.
- **Model B (direct)**: ResNet-18 with `fc` -> Linear(512, 2). Poisonous decision = argmax (i.e.
  p_poisonous > 0.5). Score = its poisonous probability.
- **Identical everything else**: torchvision ResNet-18 IMAGENET1K_V1 weights; 224 px input;
  train augmentation RandomResizedCrop(224, scale 0.3-1.0) + horizontal flip + ColorJitter(brightness,
  contrast, saturation 0.2, **no hue jitter because colour matters for mushrooms**); eval Resize(256) +
  CenterCrop(224); ImageNet normalisation. AdamW (backbone lr 1e-4, new head lr 1e-3, weight decay
  1e-4), 1 warm-up epoch then cosine decay, **12 epochs**, batch 64, mixed precision (AMP),
  channels_last. Plain cross-entropy, **no class weighting** (for either model).
- **Model selection**: keep the epoch with the **lowest validation loss**, chosen because it favours
  neither model's poisonous metrics; that model is scored **once** on the test set.
- **3 seeds per model (0, 1, 2)** -> 6 runs, ~20-31 min each on a T4.
- Sanity checks built in: always-edible baseline; observation-level split with leakage assert; species
  label coverage check; per-image prediction files saved and inspected; a CPU smoke test (418 images)
  including kill/resume before the real runs.
- Runs are resume-safe (`last.pt`), and finished runs are skipped. The seed-1 and seed-2 **binary** runs
  were stopped and resumed mid-training. Resuming on GPU originally crashed (RNG state restored onto the
  GPU); fixed in commit `d8917f3`. A resumed run is a valid seed but not bit-identical to an
  uninterrupted one, and its `train_minutes` counts only post-resume time.

### Evaluation code (`src/evaluate.py`, CPU only, reads `runs/*/test_preds.csv` + `val_preds.csv`)
Pairs A and B of the same seed on the same 5,400 test images and computes:
1. Default operating points (recall / precision / accuracy).
2. Precision-recall curves + **average precision (AP)**.
3. Matched comparisons: A's best recall at precision >= B's; B's best recall at precision >= A's
   (thresholds swept on the test set, so these are upper bounds; labelled as such).
4. **Threshold experiment** (fair, no test peeking): lower B's threshold on the **validation** set until
   B's val recall matches A's val recall, then apply it once to test.
5. Paired tests: exact **McNemar** on poisonous images (caught by one model only) and on all images
   (correct by one model only); **bootstrap 95% CI** of recall and precision differences, resampling
   **observations (gbifID), not images**, because photos of one mushroom are not independent.
6. A's species mistakes: how often a wrong species still lands on the correct poisonous/edible side.
Outputs go to `figures/eval/` (gitignored): `eval_summary.md`, `eval_per_seed.csv`,
`eval_missed_species.csv`, `fig_pr_curve.*`.

---------------------------------------------------------------------------------------------------
## 5. Results (test set, 5,400 images, 680 poisonous)

### Headline, mean ± std over 3 seeds
| | Recall | Precision | Accuracy | Avg. precision | Missed (of 680) | False alarms |
|---|---|---|---|---|---|---|
| Baseline: always edible | 0 | undefined | 0.874 | – | 680 | 0 |
| **A: species first** | **0.767 ± 0.004** | 0.805 ± 0.012 | 0.947 ± 0.002 | **0.884 ± 0.005** | 158 | 127 |
| **B: direct** | 0.624 ± 0.061 | 0.776 ± 0.060 | 0.929 ± 0.003 | 0.783 ± 0.012 | 256 | 127 |
A species top-1 accuracy (exact species): 0.549 ± 0.005.

### Per seed
| Seed | A recall / prec / acc | B recall / prec / acc | A kept epoch | B kept epoch |
|---|---|---|---|---|
| 0 | 0.766 / 0.819 / 0.949 (TP 521, FP 115, FN 159) | 0.688 / 0.710 / 0.925 (TP 468, FP 191, FN 212) | 10 | 5 |
| 1 | 0.772 / 0.798 / 0.947 (TP 525, FP 133, FN 155) | 0.568 / 0.827 / 0.931 (TP 386, FP 81, FN 294) | 12 | 3 |
| 2 | 0.763 / 0.797 / 0.946 (TP 519, FP 132, FN 161) | 0.616 / 0.792 / 0.931 (TP 419, FP 110, FN 261) | 12 | 4 |
(Kept epochs are 1-based, out of 12. Train minutes: A 31.5/26.7/28.9; B 31.2/20.3*/25.3* (*resumed).)

### Is the recall gap real? (paired, same images)
| Seed | Caught by A only | by B only | both | neither | McNemar p (recall) | Recall diff A−B [95% CI] | Precision diff A−B [95% CI] |
|---|---|---|---|---|---|---|---|
| 0 | 110 | 57 | 411 | 102 | 5.0e-05 | +0.078 [+0.040, +0.116] | +0.109 [+0.072, +0.148] |
| 1 | 165 | 26 | 360 | 129 | 6.4e-26 | +0.204 [+0.167, +0.241] | −0.029 [−0.069, +0.012] |
| 2 | 131 | 31 | 388 | 130 | 7.9e-16 | +0.147 [+0.112, +0.182] | +0.005 [−0.037, +0.045] |
- Recall advantage for A is significant in **every** seed (all p < 1e-4; CIs exclude 0).
- Precision: A was clearly better in seed 0 only; in seeds 1-2 the difference is not significant (B
  slightly higher in seed 1). **Correct claim: A catches more poisonous mushrooms at about the same
  precision.** Do NOT say "A wins on every metric" (true only for seed 0).
- Overall accuracy McNemar (all images) also favours A each seed: p = 1.1e-10, 5.1e-06, 2.9e-05.
- McNemar was run per seed, not pooled (the seeds share the same test images, so pooling would not be
  independent).

### Not a threshold artefact
- AP: A 0.887 / 0.887 / 0.879 vs B 0.785 / 0.770 / 0.795. A's PR curve is above B's almost everywhere.
- At B's precision, A could reach recall **0.82 ± 0.04** (0.869 / 0.796 / 0.796). At A's precision, B
  reaches only **0.58 ± 0.02** (0.562 / 0.582 / 0.609). (Test-swept: upper bounds.)

### Threshold experiment ("Can B just flag more?")
- B's threshold chosen on validation to match A's val recall (A val recall 0.756 / 0.744 / 0.747):
  B thresholds **0.240 / 0.162 / 0.194 (mean ~0.20)** instead of 0.5.
- On test, lowered B gets recall **0.795 ± 0.005** (matches A) but precision **0.564 ± 0.036** and
  **420 ± 60 false alarms** (443 / 465 / 352) vs A's 127. That is **~3.3× the false alarms**.
- So B *can* catch as many, but only by crying wolf far more often.

### Why B varies between seeds (training behaviour)
- B's validation loss bottoms out at epoch 3-5 and then rises while its training loss keeps falling
  (overfitting); model selection therefore keeps an early epoch, and which early epoch (and its
  precision/recall trade-off) differs by seed. Seeds 1-2 happened to keep cautious, high-precision /
  low-recall epochs. A's validation loss keeps improving to epoch 10-12, so A is very stable
  (recall std 0.004 vs 0.061).
- Our **interpretation** (stated as such on the poster): the 182-way species task acts as a richer
  training signal that resists overfitting better than one yes/no label. Not proven by this experiment.

### Where the gap is, by genus (recall on poisonous test photos, mean over seeds)
| Genus (poisonous test photos) | A | B |
|---|---|---|
| Amanita (394) | 0.80 | 0.70 |
| Mycena (176) | 0.82 | 0.65 |
| Agaricus (66) | 0.62 | 0.37 |
| Clitocybe (23) | 0.62 | 0.13 |
| Russula (21) | 0.35 | 0.29 |
Largest gaps where poisonous examples are rare (Clitocybe, Agaricus). Both struggle with Russula.

### Per poisonous species (test n; recall A / B; A exact-species rate)
Amanita muscaria 141: 0.96 / 0.88 (0.92) · Mycena rosea 92: 0.92 / 0.85 (0.85) · Mycena pura 66:
0.70 / 0.45 (0.60) · Amanita phalloides 62: 0.74 / 0.61 (0.63) · Agaricus xanthodermus 59:
0.64 / 0.38 (0.60) · Amanita pantherina 50: 0.70 / 0.65 (0.65) · Amanita citrina 40: 0.61 / 0.48 (0.32)
· Amanita porphyria 38: 0.54 / 0.46 (0.43) · Amanita virosa 37: 0.85 / 0.79 (0.75) · Amanita gemmata 26:
0.91 / 0.62 (0.85) · Clitocybe rivulosa 23: 0.62 / 0.13 (0.59) · Russula emetica 21: 0.35 / 0.29 (0.27)
· Mycena diosma 18: 0.72 / 0.35 (0.54) · Agaricus moelleri 7: 0.48 / 0.29 (0.48).
A ≥ B for every poisonous species on the 3-seed mean. (On seed 0 alone, B was slightly ahead on
A. phalloides and A. citrina; that reversed over 3 seeds.)
Typical confusions of A's misses (seed 0): Russula emetica -> R. paludosa (edible); Amanita porphyria /
pantherina -> A. excelsa, A. rubescens; Agaricus xanthodermus -> A. arvensis; Mycena pura ->
M. galericulata; Clitocybe rivulosa -> C. fragrans / C. odora.

### A's species mistakes are mostly "safe"
- A names the exact species only ~55% of the time (2,433 ± 27 wrong-species test images), yet
  **88.3% ± 0.5%** of its wrong-species predictions still land on the correct poisonous/edible side,
  and 79.5% stay in the correct genus. Of ~214 poisonous images given a wrong species, ~55 are still
  flagged poisonous because A named another poisonous species.
- (This stat was dropped from the final poster to save space; good talking point.)

---------------------------------------------------------------------------------------------------
## 6. The poster (`poster/poster.pdf`, 36"×24" landscape, one page)

Built from `poster/poster.html` + `poster/figs/*.svg` (made by `src/make_poster_figures.py` from
`runs/`) + `poster/img/*.jpg`. Rebuild: `powershell -ExecutionPolicy Bypass -File poster\build.ps1`
(or `bash poster/build.sh` from Git Bash only). Always confirm the PDF is 1 page after edits.

Design (chosen step by step with the user): "Autumn woodland" palette: warm parchment background
(#f3ebde), cream rounded cards, bark-brown headings (#4a3426). **Model A = blue #2b6cb0, model B =
burnt orange #c9602f** (validated colour-blind safe; A/B also direct-labelled), poisonous = plum
#7a3b69. Headings Constantia (serif), body Corbel, charts Calibri (Corbel's old-style digits read badly
in charts). Earlier drafts (navy dashboard style, then soft sage) were rejected as too cold.

Layout, top to bottom / left to right:
1. **Header**: title "Edible or deadly?"; subtitle "Does training a CNN to identify species first help
   it catch poisonous mushrooms?"; Ethan Gill & Joseph Kabesha · CS 445 Machine Learning · James
   Madison University · Fall 2026.
2. **Photo strip "Can you tell them apart?"**: real test-set photos (full-resolution versions from the
   GBIF / Danish Fungal Atlas records of those exact test images), with the models' verdicts, which
   held in **all 3 runs**:
   - *Agaricus* pair, "learning the species helps": *A. xanthodermus* (POISONOUS, test image
     2238516271-247663): A ✓ caught, B ✗ said edible (B's poisonous prob ~0.09). *A. arvensis* (EDIBLE,
     2238398863-14876): both ✓.
   - *Russula* pair, "both models fooled": *R. emetica* (POISONOUS, 2864911359-138239): A ✗ said
     edible, called it *R. paludosa* (prob 0.73); B ✗ said edible. *R. paludosa* (EDIBLE,
     2383042506-265759): both ✓.
   - No photo credits on the poster (user's choice).
3. **Left column**: The question (+ A/B definitions, recall as the measure) · Background [PUBLISHED
   WORK] with the 3 refs · Data & method: per-genus poisonous-share chart, A/B flow diagram
   (Photo -> ResNet-18 -> 182 species -> look up -> poisonous? vs. Photo -> ResNet-18 -> poisonous/edible),
   "same network, data and training; only the output layer differs; 3 runs each", split 70/15/15 by
   observation, test 5,400 photos / 680 poisonous.
4. **Center column** [OUR RESULTS]: two callouts "77% vs 62%" of poisonous test photos caught (A ahead
   in every run) and "127 and 127" false alarms per run (same cost) beside the main bar chart (recall /
   precision / accuracy for baseline, A, B, mean ± std over 3 runs; caption gives +8/+20/+15 points and
   paired test p < 0.0001 each run). Then "Where knowing the species helps most": per-genus recall chart
   + *Clitocybe rivulosa* photo (POISONOUS; A ✓ caught 3/3 runs, B ✗ missed 3/3; test image
   2901947492-368385).
5. **Right column**: "At every threshold" small PR curve (AP 0.88 vs 0.78) · beige box "Can B just flag
   more?" (B overfits after 3-5 epochs, so its kept epoch and recall vary; lowering B's threshold on
   validation lifts recall to 0.80 but false alarms more than triple, 420 vs 127) · dark "Take-aways"
   (species first caught ~15 points more with no extra false alarms; holds at every threshold and every
   run; close same-genus look-alikes like Russula still fool both; Limits) · references + QR code to
   github.com/Giltson1/canthiskillme- .
6. Footer: "A class project, not a guide to which mushrooms are safe to eat."

Rounding used on the poster: 77% vs 62% (0.767, 0.624); precision 0.80 vs 0.78; accuracy 0.95 / 0.93
/ baseline 0.87; "~15 points" (14.3).

---------------------------------------------------------------------------------------------------
## 7. Limitations (say these before someone else does)

- One dataset subset: Danish photos, 6 genera, 182 species; not a general mushroom identifier.
- One architecture (ResNet-18), one training recipe, 12 epochs, 3 seeds.
- Scored per image, not per observation (observation-level averaging was planned but not done).
- Few poisonous test photos in some genera (Clitocybe 23, Russula 21) -> wide error bars there.
- Images downscaled to 256 px (224 crops); fine detail (gills, stains, rings) may be lost.
- Poisonous labels are per species from FungiCLEF, taken as given; real toxicity varies in severity.
- B's result depends on early-epoch selection by val loss; a different selection rule or class
  weighting could shift B's recall/precision trade-off (the threshold experiment shows the cost).
- Matched-precision numbers sweep thresholds on the test set (upper bounds); the fair version is the
  validation-chosen threshold experiment.
- Two B runs were resumed after interruption (valid, not bit-identical).
- **Not a guide to what is safe to eat.** Data used for non-commercial coursework only.

---------------------------------------------------------------------------------------------------
## 8. Likely questions and answers

- **Why recall and not accuracy?** Only 12.7% of photos are poisonous; "always edible" is 87.4%
  accurate and catches nothing. Missing a poisonous mushroom is the costly error.
- **How do you know there's no leakage?** Split by observation (gbifID) within each species; code asserts
  every observation is in exactly one split. Different photos of the same mushroom never cross splits.
- **Isn't A just flagging "poisonous" more often?** No: same false alarms (127 vs 127), higher AP
  (0.88 vs 0.78), PR curve above B's, and to match A's recall B needs ~3.3× the false alarms.
- **Is the difference significant?** Yes, paired exact McNemar per seed: p = 5e-5, 6e-26, 8e-16;
  observation-level bootstrap CIs on the recall gap all exclude zero.
- **Why is B so variable?** It overfits after epoch 3-5; val-loss selection keeps an early epoch whose
  trade-off differs by seed (recall 0.69 / 0.57 / 0.62). A is stable (0.766 / 0.772 / 0.763).
- **How does A make a yes/no call?** Argmax species, then lookup in `labels/poisonous_species.csv`. For
  curves, its poisonous score is the summed probability of the 14 poisonous species.
- **A only gets 55% of species right; how is it better?** Its mistakes are mostly between similar
  species with the same poisonous status (88% land on the correct side, 80% same genus).
- **Why didn't you weight the classes / tune B's threshold?** Kept the comparison clean: both models
  plain cross-entropy, same selection rule. We then tested B's best-case fix (validation-tuned
  threshold) separately: it matches recall only with ~3.3× false alarms.
- **Where do the poisonous labels come from?** FungiCLEF 2023 metadata `poisonous` column, matched on
  full scientific name; all 182 species covered, no conflicts.
- **Why 256/224 px and 12 epochs?** Free Colab T4 budget: full-size images were too slow to decode;
  12 epochs ≈ 20-31 min/run, 6 runs total.
- **Why no hue augmentation?** Colour is a real identification cue for mushrooms (e.g. red Russula caps).
- **What fooled both models?** *Russula emetica* (poisonous) vs *R. paludosa* (edible): two red-capped
  Russulas; A's misses mostly called it *R. paludosa*. Same-genus look-alikes remain hard.
- **What would you do next?** Observation-level prediction (combine a sighting's photos), more seeds /
  architectures, larger images, cost-sensitive training, test on the full DF20 or other regions.
- **How were AI tools used?** Claude (AI coding assistant) wrote and debugged most code (labels, split,
  preprocessing, training, evaluation, figures, poster layout) and drafted text; the team chose the
  question and design, ran the Colab experiments, checked outputs, and made every decision. The course
  requires the README to describe this; **README section still TODO** as of 2026-12-09.

---------------------------------------------------------------------------------------------------
## 9. Where everything lives

- Repo: public GitHub `Giltson1/canthiskillme-`, branch `main`. User approves every commit/push.
- Code: `src/make_labels.py`, `src/make_split.py`, `src/preprocess.py`, `src/train.py`,
  `src/make_figures.py` (report figures + results table), `src/evaluate.py` (deeper analysis),
  `src/make_poster_figures.py` (poster SVGs). Colab driver: `notebooks/colab_run.ipynb`
  (cells 1-3 setup, 8 = seeds 1-2, 7/7b = results/figures).
- Committed data: `labels/poisonous_species.csv`, `splits/split.csv`.
- Local only (gitignored): `runs/<target>_seed<N>/` (metrics.json, log.csv, test/val_preds.csv,
  best.pt), `figures/`, `figures/eval/`. Originals on Drive `cs445_mushrooms/runs/`.
- Reports: `reports/checkpoint_report.pdf/.docx` (12/3 checkpoint, seed 0 only),
  `reports/walkthrough_script.md` (partner-feedback lines still blank).
- Poster: `poster/poster.html`, `poster/poster.pdf`, `poster/figs/`, `poster/img/`, `poster/build.ps1`,
  `poster/build.sh`; `poster/color_options.png` = scheme comparison (reference only).
- Course docs (two folders up from repo): `poster_project/Machine Learning_ Poster Projects.htm`
  (requirements: 36x24 landscape, question/background/methods/results, separate own vs. published
  results, GitHub link/QR, bullets), `ScientificPosterTips_FA12.pdf`, `445_proposal.pdf/.docx`.
- Deadlines: 4 = poster draft for in-class peer review, 5 = poster presentation (dates not recorded).
