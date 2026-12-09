"""Train one ResNet-18 run: model A (species) or model B (binary poisonous vs. not).

Both targets share everything (ImageNet-pretrained ResNet-18, data, split, augmentation,
optimiser, schedule, epochs, model selection); only the output layer and labels differ.

  --target species : 182-way classifier. Poisonous decision = look up the predicted
                     (argmax) species. p_poisonous = summed softmax over poisonous species.
  --target binary  : 2-way classifier. Poisonous decision = argmax (p_poisonous > 0.5).

Model selection: the epoch with the lowest validation loss (does not favour either target's
poisonous metrics). After training, the selected model is evaluated on val and test.

Outputs in --out_dir:
  log.csv          per-epoch train/val loss and val poisonous recall/precision/accuracy
  best.pt          weights of the selected epoch
  last.pt          full training state for resuming (deleted when the run finishes)
  val_preds.csv    per-image predictions on val   (for threshold analysis later)
  test_preds.csv   per-image predictions on test
  metrics.json     config, best epoch, val/test metrics, always-not-poisonous baseline

If the run is interrupted (Colab disconnect), run the same command again: it resumes from
last.pt. If metrics.json already exists the run is skipped (use --force to redo it).

Example:
    python src/train.py --target species --seed 0 --data_dir /content/DF20M_256 \
        --out_dir /content/drive/MyDrive/cs445_mushrooms/runs/species_seed0
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["species", "binary"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_dir", required=True, help="folder of (resized) images")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--split", default=os.path.join("splits", "split.csv"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr_backbone", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=float, default=1.0)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    p.add_argument("--limit", type=int, default=0,
                   help="smoke test: use only this many images per split")
    p.add_argument("--force", action="store_true", help="rerun even if metrics.json exists")
    p.add_argument("--skip_missing", action="store_true",
                   help="smoke test only: drop rows whose image file is missing instead of failing")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


class MushroomDataset(Dataset):
    def __init__(self, frame, data_dir, label_col, transform):
        self.paths = [os.path.join(data_dir, p) for p in frame["image_path"]]
        self.labels = frame[label_col].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            x = self.transform(img.convert("RGB"))
        return x, int(self.labels[i])


def build_transforms(img_size):
    resize = int(round(img_size * 256 / 224))
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.3, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # no hue: colour matters
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def poison_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    recall = tp / (tp + fn) if tp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")  # undefined if nothing flagged
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"recall": recall, "precision": precision, "accuracy": (tp + tn) / len(y_true),
            "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


@torch.no_grad()
def evaluate(model, loader, device, target, poison_of_class, use_amp):
    """Returns mean loss and per-image outputs needed for metrics and prediction files."""
    model.eval()
    total_loss, n = 0.0, 0
    probs_all, labels_all = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        n += len(y)
        probs_all.append(F.softmax(logits, dim=1).cpu())
        labels_all.append(y.cpu())
    probs = torch.cat(probs_all).numpy()
    labels = torch.cat(labels_all).numpy()

    out = {"loss": total_loss / n}
    if target == "species":
        pred_class = probs.argmax(1)
        out["pred_species"] = pred_class
        out["p_pred_species"] = probs.max(1)
        out["p_poisonous"] = probs[:, poison_of_class.astype(bool)].sum(1)
        out["pred_poisonous"] = poison_of_class[pred_class]
        out["true_poisonous"] = poison_of_class[labels]
        out["species_top1"] = float((pred_class == labels).mean())
    else:
        out["p_poisonous"] = probs[:, 1]
        out["pred_poisonous"] = probs.argmax(1)
        out["true_poisonous"] = labels
    return out


def save_preds(path, frame, res, class_names):
    df = frame[["image_path", "gbifID", "scientificName", "genus", "poisonous"]].copy()
    df["p_poisonous"] = res["p_poisonous"]
    df["pred_poisonous"] = res["pred_poisonous"].astype(int)
    if "pred_species" in res:
        df["pred_species_idx"] = res["pred_species"]
        df["pred_species"] = [class_names[i] for i in res["pred_species"]]
        df["p_pred_species"] = res["p_pred_species"]
    df.to_csv(path, index=False, encoding="utf-8")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    last_path = os.path.join(args.out_dir, "last.pt")
    best_path = os.path.join(args.out_dir, "best.pt")
    log_path = os.path.join(args.out_dir, "log.csv")
    if os.path.exists(metrics_path) and not args.force:
        print(f"{metrics_path} exists; run already finished (use --force to redo).")
        return

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))

    # ---- data ----
    split = pd.read_csv(args.split)
    exists = split["image_path"].map(lambda p: os.path.exists(os.path.join(args.data_dir, p)))
    if not exists.all():
        msg = f"{(~exists).sum()} of {len(split)} images missing from {args.data_dir}"
        if not args.skip_missing:
            raise SystemExit(msg + " (rerun preprocess.py, or --skip_missing for a smoke test)")
        print("WARNING:", msg, "- skipping them")
    classes = (split[["species_idx", "scientificName", "poisonous"]]
               .drop_duplicates().sort_values("species_idx"))
    assert (classes["species_idx"].to_numpy() == np.arange(len(classes))).all()
    class_names = classes["scientificName"].tolist()
    poison_of_class = classes["poisonous"].to_numpy().astype(int)

    split = split[exists]
    frames = {s: split[split["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    if args.limit:
        frames = {s: f.sample(n=min(args.limit, len(f)), random_state=0).reset_index(drop=True)
                  for s, f in frames.items()}
    label_col = "species_idx" if args.target == "species" else "poisonous"
    num_outputs = len(class_names) if args.target == "species" else 2

    train_tf, eval_tf = build_transforms(args.img_size)
    g = torch.Generator()
    g.manual_seed(args.seed)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     pin_memory=use_amp, worker_init_fn=seed_worker,
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(MushroomDataset(frames["train"], args.data_dir, label_col, train_tf),
                              shuffle=True, drop_last=True, generator=g, **loader_kw)
    val_loader = DataLoader(MushroomDataset(frames["val"], args.data_dir, label_col, eval_tf),
                            shuffle=False, **loader_kw)
    test_loader = DataLoader(MushroomDataset(frames["test"], args.data_dir, label_col, eval_tf),
                             shuffle=False, **loader_kw)
    print({s: len(f) for s, f in frames.items()}, f"target={args.target} outputs={num_outputs}")

    # ---- model ----
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_outputs)
    model = model.to(device).to(memory_format=torch.channels_last)

    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": head_params, "lr": args.lr_head},
    ], weight_decay=args.weight_decay)

    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_val_loss, best_epoch, log_rows = 0, float("inf"), -1, []
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)  # our own file
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        # RNG states must be CPU ByteTensors; map_location above moved them to the GPU
        torch.set_rng_state(state["torch_rng"].cpu())
        g.set_state(state["loader_rng"].cpu())
        start_epoch, best_val_loss, best_epoch = state["epoch"] + 1, state["best_val_loss"], state["best_epoch"]
        log_rows = pd.read_csv(log_path).to_dict("records") if os.path.exists(log_path) else []
        log_rows = [r for r in log_rows if r["epoch"] < start_epoch]  # drop a half-saved epoch
        print(f"Resumed from epoch {start_epoch} (best val loss {best_val_loss:.4f} @ {best_epoch})")

    # ---- train ----
    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        run_loss, run_correct, run_n = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            run_loss += loss.item() * len(y)
            run_correct += (logits.argmax(1) == y).sum().item()
            run_n += len(y)

        val = evaluate(model, val_loader, device, args.target, poison_of_class, use_amp)
        vm = poison_metrics(val["true_poisonous"], val["pred_poisonous"])
        row = {"epoch": epoch, "train_loss": run_loss / run_n, "train_acc": run_correct / run_n,
               "val_loss": val["loss"], "val_recall": vm["recall"], "val_precision": vm["precision"],
               "val_accuracy": vm["accuracy"], "val_species_top1": val.get("species_top1", np.nan),
               "lr_backbone": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0}
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(log_path, index=False)

        improved = val["loss"] < best_val_loss
        if improved:
            best_val_loss, best_epoch = val["loss"], epoch
            torch.save(model.state_dict(), best_path)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "torch_rng": torch.get_rng_state(), "loader_rng": g.get_state(),
                    "epoch": epoch, "best_val_loss": best_val_loss, "best_epoch": best_epoch},
                   last_path)
        print(f"epoch {epoch + 1}/{args.epochs}  train_loss {row['train_loss']:.4f}  "
              f"val_loss {val['loss']:.4f}  val_recall {vm['recall']:.3f}  "
              f"val_precision {vm['precision']:.3f}  val_acc {vm['accuracy']:.3f}"
              + (f"  species_top1 {val['species_top1']:.3f}" if "species_top1" in val else "")
              + f"  {row['seconds']:.0f}s" + ("  *best*" if improved else ""), flush=True)

    # ---- final evaluation with the selected epoch ----
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    results = {}
    for name, loader in [("val", val_loader), ("test", test_loader)]:
        res = evaluate(model, loader, device, args.target, poison_of_class, use_amp)
        m = poison_metrics(res["true_poisonous"], res["pred_poisonous"])
        m["loss"] = res["loss"]
        if "species_top1" in res:
            m["species_top1"] = res["species_top1"]
        results[name] = m
        save_preds(os.path.join(args.out_dir, f"{name}_preds.csv"), frames[name], res, class_names)

    baseline = poison_metrics(frames["test"]["poisonous"], np.zeros(len(frames["test"])))
    summary = {"config": vars(args), "best_epoch": best_epoch, "best_val_loss": best_val_loss,
               "train_minutes": (time.time() - t_start) / 60, "val": results["val"],
               "test": results["test"], "test_baseline_always_edible": baseline}
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)
    if os.path.exists(last_path):
        os.remove(last_path)

    t = results["test"]
    print(f"\nTEST ({args.target}, seed {args.seed}, best epoch {best_epoch + 1}): "
          f"recall {t['recall']:.3f}  precision {t['precision']:.3f}  accuracy {t['accuracy']:.3f}"
          + (f"  species_top1 {t['species_top1']:.3f}" if "species_top1" in t else ""))
    print(f"Baseline (always not poisonous): recall 0.000  accuracy {baseline['accuracy']:.3f}")


if __name__ == "__main__":
    main()
