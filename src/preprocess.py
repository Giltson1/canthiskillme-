"""Resize the DF20-Mini images once so training does not decode 13 GB of full-size JPEGs per epoch.

Reads the image tar.gz as a stream (a file path, or "-" for stdin so the download can be piped
straight in without storing the 13 GB archive), resizes each image so its shorter side is
--size pixels (keeping aspect ratio, applying EXIF rotation), and writes it as JPEG to --out
under its original file name (flat folder, matching `image_path` in splits/split.csv).

Colab example (download and resize in one pass):
    curl -s http://ptak.felk.cvut.cz/plants/DanishFungiDataset/DF20M-images.tar.gz \
        | python src/preprocess.py --tar - --out /content/DF20M_256
Images that already exist in --out are skipped, so an interrupted run can be restarted.
"""
import argparse
import io
import os
import sys
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from PIL import Image, ImageOps

BATCH = 512  # images held in memory at once (bounded so a 13 GB stream never fills RAM)


def resize_one(item):
    name, data, out_dir, size = item
    try:
        img = Image.open(io.BytesIO(data))
        img.draft("RGB", (size * 2, size * 2))  # fast JPEG decode at reduced scale
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        scale = size / min(w, h)
        if scale < 1:
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
        img.save(os.path.join(out_dir, name), "JPEG", quality=90)
        return name, None
    except Exception as e:  # report and continue; missing files are listed at the end
        return name, repr(e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tar", required=True, help='path to DF20M-images.tar.gz, or "-" for stdin')
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--split", default=os.path.join("splits", "split.csv"))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    wanted = set(pd.read_csv(args.split)["image_path"])
    done = set(os.listdir(args.out))
    print(f"{len(wanted)} images wanted, {len(wanted & done)} already in {args.out}", flush=True)

    stream = sys.stdin.buffer if args.tar == "-" else open(args.tar, "rb")
    tar = tarfile.open(fileobj=stream, mode="r|*")

    errors, written, seen, t0 = [], 0, 0, time.time()
    batch = []
    with ProcessPoolExecutor(args.workers) as pool:
        def flush():
            nonlocal written
            for name, err in pool.map(resize_one, batch, chunksize=16):
                if err:
                    errors.append((name, err))
                else:
                    written += 1
            batch.clear()

        try:
            for member in tar:
                if not member.isfile():
                    continue
                name = os.path.basename(member.name)
                if name not in wanted:
                    continue
                seen += 1
                if name in done:
                    continue
                batch.append((name, tar.extractfile(member).read(), args.out, args.size))
                if len(batch) >= BATCH:
                    flush()
                    print(f"  {written} written, {seen} seen, {time.time() - t0:.0f}s", flush=True)
        except (tarfile.TarError, EOFError, OSError, zlib.error) as e:
            print(f"WARNING: archive stream ended early ({e!r}); rerun to fetch the rest.")
        flush()

    missing = wanted - set(os.listdir(args.out))
    print(f"Done in {time.time() - t0:.0f}s: wrote {written}, errors {len(errors)}, "
          f"missing {len(missing)} of {len(wanted)}")
    for name, err in errors[:20]:
        print("  error:", name, err)
    if missing:
        print("  e.g. missing:", sorted(missing)[:10])
        sys.exit(1)


if __name__ == "__main__":
    main()
