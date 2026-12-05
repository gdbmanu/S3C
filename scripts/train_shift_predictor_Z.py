"""Shift predictor (sonde du déplacement) sur des vecteurs [CLS] pré-enregistrés.

Reprend la logique de train_shift_predictor.py (paires de vues tirées parmi les n_vues de chaque image,
toutes deux décalées, cible = position(vue 2) - position(vue 1), ShiftPredictor2, AdamW, warmup + cosinus),
avec une config YAML, un log au format des runs précédents (epoch, batch, train_loss, val_loss) et une
validation finale sur toute la base de test (ligne batch = -1).

Exemple :
  python scripts/train_shift_predictor_Z.py --config configs/shift_predictor_Z.yaml
  python scripts/train_shift_predictor_Z.py --config configs/shift_predictor_Z.yaml training.epochs=1 training.val_batches=2
"""
import argparse
from datetime import datetime
from pathlib import Path

import yaml

from s3c.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="ex: training.epochs=50")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    print(yaml.dump(cfg, sort_keys=False))

    # imports locaux après lecture de la config
    import pandas as pd
    import torch
    import torch.nn as nn
    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from s3c.models.heads import ShiftPredictor2
    from s3c.data.datasets import ImageNetZDataset

    m, d, t = cfg["model"], cfg["data"], cfg["training"]
    device = t["device"]
    torch.manual_seed(t["seed"])

    amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "none": None}[t["amp"]]
    use_amp = amp_dtype is not None

    z_dir = Path(d["z_dir"]).expanduser()
    for split in ("train", "val"):
        if not (z_dir / split).is_dir():
            raise FileNotFoundError(f"{z_dir / split} introuvable : la base Z doit contenir train/ et val/")

    # ── nom du run et dossier de sortie ──────────────────────────────────
    # fichiers : <run du teacher>_shift_predictor_<date>_{checkpoint.pt, training_log.csv, config.yaml}
    date = str(t["run_name"]) if t["run_name"] else datetime.now().strftime("%Y%m%d")
    run_name = f"{cfg['teacher']['run']}_shift_predictor_{date}"
    save_dir = Path(t["save_dir"]).expanduser()
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"{run_name}_checkpoint.pt"
    log_path = save_dir / f"{run_name}_training_log.csv"
    if ckpt_path.exists():
        raise FileExistsError(f"{ckpt_path} existe déjà : changez training.run_name pour ne pas l'écraser.")
    with open(save_dir / f"{run_name}_config.yaml", "w") as f:
        yaml.dump(cfg, f, sort_keys=False)

    # ── données ──────────────────────────────────────────────────────────
    train_set = ImageNetZDataset(z_dir / "train")
    val_set = ImageNetZDataset(z_dir / "val")
    loader_kw = dict(batch_size=t["batch_size"], num_workers=d["num_workers"], pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_set, shuffle=True, **loader_kw)
    n_views, n_views_val = train_set[0][0].shape[0], val_set[0][0].shape[0]
    print(f"Base Z : {len(train_set)} images (train, {n_views} vues), {len(val_set)} (val, {n_views_val} vues)")

    def make_pairs(zs, xs, ys, n_pairs=1):
        """n_pairs paires de vues distinctes par image (disjointes), tirées au hasard.
        Retourne z1, z2 (B*n_pairs, D) et la cible a = pos(vue 2) - pos(vue 1) (B*n_pairs, 2)."""
        B = zs.shape[0]
        perm = torch.rand(B, zs.shape[1], device=zs.device).argsort(dim=1)[:, : 2 * n_pairs]   # n_vues du split
        i1, i2 = perm[:, 0::2], perm[:, 1::2]                       # (B, n_pairs)
        rows = torch.arange(B, device=zs.device).unsqueeze(1)
        z1, z2 = zs[rows, i1].flatten(0, 1), zs[rows, i2].flatten(0, 1)
        a = torch.stack([xs[rows, i2] - xs[rows, i1], ys[rows, i2] - ys[rows, i1]], dim=-1).flatten(0, 1)
        return z1, z2, a

    # ── tête et optimisation ─────────────────────────────────────────────
    shift_predictor = ShiftPredictor2(emb_dim=m["emb_dim"], hidden_dim=t["head_hidden_dim"],
                                      dropout=t["dropout"]).to(device)
    optimizer = torch.optim.AdamW(shift_predictor.parameters(), lr=float(t["lr"]),
                                  weight_decay=float(t["weight_decay"]))
    n_warm = t["warmup_epochs"] if t["warmup_epochs"] is not None else (
        t["epochs"] // 6 if t["epochs"] > 30 else 5)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[LinearLR(optimizer, start_factor=float(t["warmup_start_factor"]), total_iters=n_warm),
                    CosineAnnealingLR(optimizer, T_max=max(t["epochs"] - n_warm, 1))],
        milestones=[n_warm],
    )
    mse = nn.MSELoss()

    @torch.no_grad()
    def evaluate(max_batches=None, n_pairs=1):
        """MSE moyenne par paire ; sur toute la base si max_batches=None."""
        shift_predictor.eval()
        loss_sum, count = 0.0, 0
        for i, (zs, xs, ys, _) in enumerate(val_loader):
            if max_batches is not None and i >= max_batches:
                break
            zs, xs, ys = zs.to(device, non_blocking=True), xs.to(device), ys.to(device)
            z1, z2, a = make_pairs(zs, xs, ys, n_pairs)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = shift_predictor(z1, z2)
            loss_sum += mse(out.float(), a).item() * a.shape[0]
            count += a.shape[0]
        shift_predictor.train()
        return loss_sum / count

    def save(epoch, batch):
        torch.save({"epoch": epoch, "batch": batch, "shift_predictor": shift_predictor.state_dict(),
                    "history": history}, ckpt_path)
        pd.DataFrame(history).to_csv(log_path, index=False)

    # ── entraînement ─────────────────────────────────────────────────────
    history = {"epoch": [], "batch": [], "train_loss": [], "val_loss": []}
    shift_predictor.train()
    for epoch in range(t["epochs"]):
        running_loss = torch.zeros((), device=device)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{t['epochs']}")
        for batch_idx, (zs, xs, ys, _) in enumerate(pbar):
            zs, xs, ys = zs.to(device, non_blocking=True), xs.to(device), ys.to(device)
            z1, z2, a = make_pairs(zs, xs, ys)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = shift_predictor(z1, z2)
            loss = mse(out.float(), a)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach()

            if (batch_idx + 1) % t["log_interval"] == 0:
                train_loss = running_loss.item() / t["log_interval"]
                running_loss.zero_()
                val_loss = evaluate(max_batches=t["val_batches"])
                pbar.set_postfix({"train": f"{train_loss:.4f}", "val": f"{val_loss:.4f}"})
                for k, v in zip(history, (epoch + 1, batch_idx + 1, train_loss, val_loss)):
                    history[k].append(v)
                pd.DataFrame(history).to_csv(log_path, index=False)

        if (epoch + 1) % t["checkpoint_every"] == 0:
            save(epoch, len(train_loader))
        scheduler.step()

    # ── test final sur toute la base : toutes les paires disjointes de chaque image ──
    # (n_views // 2 paires par image ; même espérance qu'une paire aléatoire, variance bien plus faible)
    if t["final_full_val"]:
        torch.manual_seed(t["seed"])
        val_loss = evaluate(n_pairs=n_views_val // 2)
        print(f"Test complet : MSE = {val_loss:.5f} ({len(val_set)} images x {n_views_val // 2} paires)")
        for k, v in zip(history, (t["epochs"], -1, float("nan"), val_loss)):
            history[k].append(v)
    save(t["epochs"] - 1, len(train_loader))
    print(f"✅ Terminé : {log_path}")


if __name__ == "__main__":
    main()
