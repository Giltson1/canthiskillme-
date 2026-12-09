# Working notes (Claude memory for this project)

## How to resume in a new session
0. **Read `experiment_briefing.md` first**: full recap of the experiment, every result (per seed), the poster contents and likely Q&A.
1. Read `implementation_plan.md` (status + "Next session" list) and this file.
2. Check the repo: `git log --oneline -5` (last known: `7cf33c0`, 2026-12-03; evaluate.py committed 2026-12-09 as `1951f41`) and `git status`.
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
- Poster: landscape 36"x24" (course page `poster_project/Machine Learning_ Poster Projects.htm`). Deadline 4 = draft for in-class peer review, Deadline 5 = presentation; dates not recorded.
- Poster requirements (course page): question/goal, literature background, methods, results; clearly separate own results from papers' results; link or QR to GitHub; bullets over paragraphs. README must briefly describe how AI tools were used (not done yet).

## Poster (draft built 2026-12-09)
- `poster/poster.html` -> `poster/poster.pdf` via `powershell -ExecutionPolicy Bypass -File poster/build.ps1` (or `bash poster/build.sh` from Git Bash only; `bash` in PowerShell opens WSL, which has no Python). Runs src/make_poster_figures.py -> poster/figs/*.svg, then headless Chrome print-to-pdf. PC has Python 3.8 (has numpy/pandas/matplotlib) and 3.13 (does not); build.ps1 picks the one with the packages. Check page count = 1 after edits; it overflows to 2 pages easily.
- 4 columns: Question/Background/Data | Split/Methods/Training/A's errors | Results/PR curve | Threshold table/Genus/Conclusions/Refs. Tags "Published work" vs "Our results".
- No example mushroom photos yet (images only on Drive cache DF20M_256.tar).

## Results log
- 2026-12-03, seed 0, 12 epochs, ~31 min/run on T4 (test set: 5,400 images, 680 poisonous):
  - A (species→lookup): recall 0.766 (521 caught, 159 missed), precision 0.819 (115 false alarms), accuracy 0.949, species top-1 0.544, best epoch 10.
  - B (direct binary): recall 0.688 (468 caught, 212 missed), precision 0.710 (191 false alarms), accuracy 0.925, best epoch 5.
  - Baseline (always edible): accuracy 0.874, recall 0.
  - A wins on all three metrics (no trade-off). Per-genus recall A vs B: Amanita 0.79/0.76 (n=394), Mycena 0.81/0.72 (176), Agaricus 0.70/0.48 (66), Clitocybe 0.57/0.17 (23), Russula 0.33/0.33 (21).
  - B's validation recall was unstable early (0.34–0.68 over epochs 1–5); A's rose more steadily.
- 2026-12-09, src/evaluate.py on seed 0 (outputs in figures/eval/, gitignored):
  - Average precision A 0.887 vs B 0.785. A's best recall at B's precision 0.869; B's best recall at A's precision 0.562 (test-swept, upper bounds).
  - Threshold experiment: B threshold picked on val (0.24) to match A's val recall -> test recall 0.800, precision 0.551, 443 false alarms (A: 0.766 / 0.819 / 115).
  - Paired: caught by A only 110 vs B only 57, McNemar p = 5e-5; accuracy McNemar p = 1e-10. Observation-bootstrap 95% CI recall diff +0.078 [+0.040, +0.116], precision diff +0.109 [+0.072, +0.148].
  - Walkthrough claim VERIFIED: 88.9% of A's wrong-species predictions land on the correct poisonous/edible side; 79.5% stay in the correct genus.
  - Hardest poisonous species: Russula emetica (recall 0.33 both, confused with R. paludosa), Amanita porphyria 0.53, Amanita citrina A 0.57 / B 0.62. B beats A on A. phalloides (0.74 vs 0.69) and A. citrina.
- 2026-12-09, ALL 3 SEEDS (0,1,2) done; figures/ and figures/eval/ regenerated (mean ± std):
  - A: recall 0.767 ± 0.004, precision 0.805 ± 0.012, accuracy 0.947 ± 0.002, AP 0.884 ± 0.005, species top-1 0.549.
  - B: recall 0.624 ± 0.061, precision 0.776 ± 0.060, accuracy 0.929 ± 0.003, AP 0.783 ± 0.012.
  - Per seed B recall/precision: 0.688/0.710, 0.568/0.827, 0.616/0.792. In seeds 1-2 B's precision is slightly above A's (CI of precision diff crosses 0); recall diff CI excludes 0 in every seed (+0.078, +0.204, +0.147). McNemar recall p: 5e-5, 6e-26, 8e-16.
  - A recall at B's precision 0.820 ± 0.042; B recall at A's precision 0.584 ± 0.024.
  - Threshold experiment: B threshold 0.198 ± 0.039 -> test recall 0.795 ± 0.005, precision 0.564 ± 0.036, 420 ± 60 false alarms (A: 127 ± 10).
  - 88.3% ± 0.5% of A's wrong-species predictions land on the correct side.
  - B overfits early: val loss bottoms at epoch 3-5 then rises while train loss keeps falling; kept epochs 5/3/4 (1-based). A's val loss keeps improving (kept 10/12/12). B's seed variance comes from which early epoch is kept. AP (threshold-free) is the most robust headline: A > B by ~0.10 with small std.
  - Seed-1/2 binary runs were stopped and resumed (GPU resume bug fixed in d8917f3); their train_minutes only count post-resume time.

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
