"""Make the fixed 70/15/15 train/val/test split, grouped by observation (gbifID).

An observation is one sighting of one mushroom and can have several photos; all photos of an
observation go to the same split, so the same mushroom is never in both train and test.
Every observation has a single species, so we split each species' observations separately
(70/15/15, at least one observation in val and test). That keeps all 182 species and both
poisonous/edible classes present in every split.

The split is fixed (seed 0) and shared by every training run; seeds in train.py only change
initialisation, shuffling and augmentation.

Run from the repo root (after src/make_labels.py):
    python src/make_split.py
Writes splits/split.csv.
"""
import os

import numpy as np
import pandas as pd

DF20M_FILES = ["DF20M-train_metadata_PROD.csv", "DF20M-public_test_metadata_PROD.csv"]
LABELS = os.path.join("labels", "poisonous_species.csv")
OUT = os.path.join("splits", "split.csv")
SPLIT_SEED = 0
VAL_FRAC = 0.15
TEST_FRAC = 0.15


def main():
    df = pd.concat([pd.read_csv(f) for f in DF20M_FILES], ignore_index=True)
    labels = pd.read_csv(LABELS)

    n_before = len(df)
    df = df.merge(labels[["scientificName", "poisonous"]], on="scientificName", how="inner")
    if len(df) != n_before:
        print(f"Dropped {n_before - len(df)} images of species without a poisonous label")

    # Class index: species sorted by scientificName (same order as labels/poisonous_species.csv)
    classes = sorted(df["scientificName"].unique())
    df["species_idx"] = df["scientificName"].map({s: i for i, s in enumerate(classes)})

    assert (df.groupby("gbifID")["scientificName"].nunique() == 1).all(), \
        "an observation has photos of more than one species"

    rng = np.random.default_rng(SPLIT_SEED)
    obs_split = {}
    for _, group in df.groupby("scientificName"):
        obs = np.array(sorted(group["gbifID"].unique()))
        rng.shuffle(obs)
        n = len(obs)
        n_test = max(1, int(round(TEST_FRAC * n)))
        n_val = max(1, int(round(VAL_FRAC * n)))
        for o in obs[:n_test]:
            obs_split[o] = "test"
        for o in obs[n_test:n_test + n_val]:
            obs_split[o] = "val"
        for o in obs[n_test + n_val:]:
            obs_split[o] = "train"
    df["split"] = df["gbifID"].map(obs_split)

    # Leakage check: every observation in exactly one split
    assert (df.groupby("gbifID")["split"].nunique() == 1).all(), "observation in two splits"
    assert df["split"].notna().all()

    out = df[["image_path", "gbifID", "scientificName", "genus", "species_idx",
              "poisonous", "split"]].sort_values(["split", "image_path"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8")

    print(f"Wrote {OUT}")
    summary = out.groupby("split").agg(
        images=("image_path", "size"),
        observations=("gbifID", "nunique"),
        species=("scientificName", "nunique"),
        poisonous_images=("poisonous", "sum"),
    )
    summary["poisonous_share"] = (summary["poisonous_images"] / summary["images"]).round(3)
    summary["image_share"] = (summary["images"] / summary["images"].sum()).round(3)
    print(summary.loc[["train", "val", "test"]].to_string())


if __name__ == "__main__":
    main()
