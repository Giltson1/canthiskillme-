"""Build labels/poisonous_species.csv: one row per DF20-Mini species with a 0/1 poisonous flag.

The poisonous flag comes from the FungiCLEF 2023 metadata (Picek et al. 2023), which marks every
DF20 species as poisonous (1) or not (0). We match on `scientificName` (full name incl. author),
which covers all 182 DF20-Mini classes; the `species` column is missing for one DF20-Mini class
(Clitocybe nitrophila) and merges two others, so it is not used as the key.

Run from the repo root:
    python src/make_labels.py
Downloads the two FungiCLEF CSVs (~135 MB) into data/fungiclef/ if they are not there yet.
"""
import os
import urllib.request

import pandas as pd

BASE_URL = "http://ptak.felk.cvut.cz/plants/DanishFungiDataset/"
FC_FILES = [
    "FungiCLEF2023_train_metadata_PRODUCTION.csv",
    "FungiCLEF2023_val_metadata_PRODUCTION.csv",
]
FC_DIR = os.path.join("data", "fungiclef")
DF20M_FILES = ["DF20M-train_metadata_PROD.csv", "DF20M-public_test_metadata_PROD.csv"]
OUT = os.path.join("labels", "poisonous_species.csv")


def main():
    os.makedirs(FC_DIR, exist_ok=True)
    fc_parts = []
    for name in FC_FILES:
        path = os.path.join(FC_DIR, name)
        if not os.path.exists(path):
            print("Downloading", name)
            urllib.request.urlretrieve(BASE_URL + name, path)
        fc_parts.append(pd.read_csv(path, usecols=["scientificName", "poisonous"]))
    fc = pd.concat(fc_parts)

    flags = fc.groupby("scientificName")["poisonous"].agg(["min", "max"])

    df = pd.concat([pd.read_csv(f) for f in DF20M_FILES])
    species = (
        df.groupby("scientificName")
        .agg(genus=("genus", "first"), species=("species", "first"),
             n_images=("image_path", "size"), n_observations=("gbifID", "nunique"))
        .reset_index()
    )
    species = species.merge(flags, left_on="scientificName", right_index=True, how="left")

    missing = species[species["max"].isna()]
    ambiguous = species[species["min"] != species["max"]].dropna(subset=["max"])
    if len(missing):
        print(f"WARNING: {len(missing)} species have no FungiCLEF label and are dropped:")
        print(missing[["scientificName", "n_images"]].to_string(index=False))
    if len(ambiguous):
        print(f"WARNING: {len(ambiguous)} species have conflicting labels; marked poisonous (safer):")
        print(ambiguous[["scientificName", "n_images"]].to_string(index=False))

    species = species.dropna(subset=["max"])
    species["poisonous"] = species["max"].astype(int)
    species["source"] = "FungiCLEF2023 metadata"
    species = species[["scientificName", "species", "genus", "poisonous",
                       "n_images", "n_observations", "source"]]
    species = species.sort_values("scientificName").reset_index(drop=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    species.to_csv(OUT, index=False, encoding="utf-8")

    pois = species[species["poisonous"] == 1]
    print(f"Wrote {OUT}: {len(species)} species, {len(pois)} poisonous")
    print(f"Images: {species['n_images'].sum()} total, {pois['n_images'].sum()} poisonous "
          f"({pois['n_images'].sum() / species['n_images'].sum():.1%})")
    print("\nPoisonous images per genus:")
    by_genus = species.groupby("genus").apply(
        lambda g: pd.Series({"poisonous_species": g["poisonous"].sum(),
                             "species": len(g),
                             "poisonous_images": g.loc[g["poisonous"] == 1, "n_images"].sum(),
                             "images": g["n_images"].sum()}))
    print(by_genus.to_string())


if __name__ == "__main__":
    main()
