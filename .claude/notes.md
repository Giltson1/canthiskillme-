# Working notes (Claude memory for this project)

## How to resume in a new session
1. Read `implementation_plan.md` (status + "Next session" list) and this file.
2. Check the repo: `git log --oneline -5` (last known: `7cf33c0`, 2026-12-03) and `git status`.
3. Ask the user for: partner feedback from the 12/3 class, the poster due date, and whether seeds 1–2 have been run on Colab.
4. Run outputs live on Google Drive (`My Drive/cs445_mushrooms/runs/`), not in the repo. Local `figures/` holds the seed-0 figures (gitignored).

## Project facts
- CS 445 poster project, Ethan Gill + Joseph Kabesha. Repo `canthiskillme-` (public GitHub: Giltson1/canthiskillme-, branch `main`). The user approves each commit/push explicitly.
- Proposal PDF/DOCX are two folders up: `poster_project/445_proposal.*`. README.md is the project plan.
- Compute: free Google Colab T4 via `notebooks/colab_run.ipynb`. Local machine has no torch in system Python 3.8; a CPU torch venv was made in a session scratchpad for smoke tests (may be gone).
- Word 16 is installed locally; PowerShell COM (`Word.Application`) works for reformatting .docx and exporting PDF.
- Drive layout: `cs445_mushrooms/` → `DF20M_256.tar` (~1.2 GB image cache), `runs/<target>_seed<N>/` (metrics.json, log.csv, test_preds.csv, val_preds.csv, best.pt), `figures/`.

## Deadlines
- **Thu 2026-12-03:** checkpoint report + 5-min partner walkthrough. Done (report in `reports/`).
- Poster: due date not recorded yet.

## Results log
- 2026-12-03, seed 0, 12 epochs, ~31 min/run on T4 (test set: 5,400 images, 680 poisonous):
  - A (species→lookup): recall 0.766 (521 caught, 159 missed), precision 0.819 (115 false alarms), accuracy 0.949, species top-1 0.544, best epoch 10.
  - B (direct binary): recall 0.688 (468 caught, 212 missed), precision 0.710 (191 false alarms), accuracy 0.925, best epoch 5.
  - Baseline (always edible): accuracy 0.874, recall 0.
  - A wins on all three metrics (no trade-off). Per-genus recall A vs B: Amanita 0.79/0.76 (n=394), Mycena 0.81/0.72 (176), Agaricus 0.70/0.48 (66), Clitocybe 0.57/0.17 (23), Russula 0.33/0.33 (21).
  - B's validation recall was unstable early (0.34–0.68 over epochs 1–5); A's rose more steadily.
- Unverified claim in the walkthrough script: most of A's species mistakes land on the correct poisonous/edible side (inferred from 54% top-1 vs 95% accuracy). Verify with test_preds.csv.

## Report
- Online doc: https://claude.ai/artifact/1TQsWsKUBTXMTkES5bDDgG (private to the user; six suggested edits accepted 2026-12-03).
- `reports/checkpoint_report.docx` and `.pdf`: 2 pages, made by exporting the doc to .docx, then reformatting in Word (10 pt body, 0.6"/0.75" margins, 3.7" figure, 9 pt table/references). The doc's own PDF export is 5 pages.

## Decisions log
- 2026-12-02: Poisonous labels = FungiCLEF 2023 train+val metadata `poisonous` column (http://ptak.felk.cvut.cz/plants/DanishFungiDataset/FungiCLEF2023_{train,val}_metadata_PRODUCTION.csv), matched on `scientificName`. All 182 DF20M classes covered, no conflicts. 14 poisonous species, 4,608/36,393 images (12.7%). Amanita 48% poisonous, Boletus 0%, Russula 1.4%.
- 2026-12-02: Class label = `scientificName` (182 classes, as in the DF20 paper). `species` is NaN for Clitocybe nitrophila and merges two pairs.
- 2026-12-02: Split = per-species shuffle of gbifIDs, 70/15/15, seed 0 → 25,503 / 5,490 / 5,400 images, all 182 species in every split, ~13% poisonous each. Committed as splits/split.csv.
- 2026-12-02: Images pre-resized to 256px short side (src/preprocess.py, streamed from the 13.4 GB tar.gz); cache ≈1.2 GB tar on Drive.
- 2026-12-02: Training defaults: ResNet-18 IMAGENET1K_V1, AdamW (backbone 1e-4, head 1e-3, wd 1e-4), 1-epoch warmup + cosine, 12 epochs, bs 64, 224px, AMP, plain CE, select by lowest val loss. Same for A and B.
- 2026-12-02: Smoke test (418 imgs, CPU) passed for both targets incl. kill/resume.
- 2026-12-03: Figure colours: A = #257de0 (blue), B = #f47230 (orange), baseline grey; validated for colour-blind separation.
