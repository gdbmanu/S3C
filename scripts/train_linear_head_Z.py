"""Tête linéaire (classification ImageNet) sur des vecteurs [CLS] pré-enregistrés.

Même logique que train_shift_predictor_Z.py (base Z, config YAML, log au format des runs précédents,
test final sur toute la base), avec la tête et l'optimisation de train_linear_head.py :
LayerNorm (gelée DINO par défaut) + projection linéaire, SGD Nesterov, warmup linéaire puis cosinus.
Une vue tirée au hasard parmi les n_vues de chaque image (équivalent de n_uplet=1, start_center=false).

Exemple (depuis scripts/) :
  python train_linear_head_Z.py --config ../configs/linear_probe_Z.yaml     # teacher standard (fovea) 20261125
  python train_linear_head_Z.py --config ../configs/linear_probe_Z.yaml teacher.run=20261105 \
      data.z_dir=data/Imagenet_Z_ablat_full training.save_dir=../checkpoints/checkpoints_teacher_student_ablat   # ablat
  python train_linear_head_Z.py --config ../configs/linear_probe_Z.yaml training.epochs=1 training.val_batches=2
"""
import argparse
from datetime import datetime
from pathlib import Path

import yaml

from s3c.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="ex: training.epochs=50 data.z_dir=data/Imagenet_Z_ablat")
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
    from s3c.data.datasets import ImageNetZDataset

    m, d, t = cfg["model"], cfg["data"], cfg["training"]
    device = t["device"]
    torch.manual_seed(t["seed"])

    z_dir = Path(d["z_dir"]).expanduser()
    for split in ("train", "val"):
        if not (z_dir / split).is_dir():
            raise FileNotFoundError(f"{z_dir / split} introuvable : la base Z doit contenir train/ et val/")

    # ── nom du run et dossier de sortie ──────────────────────────────────
    # fichiers : <run du teacher>_linear_head_<date>_{checkpoint.pt, training_log.csv, config.yaml}
    date = str(t["run_name"]) if t["run_name"] else datetime.now().strftime("%Y%m%d")
    run_name = f"{cfg['teacher']['run']}_linear_head_{date}"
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
    if train_set.classes != val_set.classes or len(train_set.classes) != t["num_classes"]:
        raise ValueError(f"classes incohérentes : {len(train_set.classes)} (train), "
                         f"{len(val_set.classes)} (val), num_classes={t['num_classes']}")
    loader_kw = dict(batch_size=t["batch_size"], num_workers=d["num_workers"], pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_set, shuffle=True, **loader_kw)   # shuffle : les checks intermédiaires couvrent toutes les classes
    n_views, n_views_val = train_set[0][0].shape[0], val_set[0][0].shape[0]
    print(f"Base Z : {len(train_set)} images (train, {n_views} vues), {len(val_set)} (val, {n_views_val} vues)")

    def random_view(zs):
        """Une vue tirée au hasard par image : (B, n_vues, D) -> (B, D)."""
        idx = torch.randint(zs.shape[1], (zs.shape[0],), device=zs.device)
        return zs[torch.arange(zs.shape[0], device=zs.device), idx]

    # ── tête linéaire = LayerNorm + projection ───────────────────────────
    # Les z sont enregistrés sans la norme finale du backbone : elle est placée dans la tête.
    #   frozen_dino : LayerNorm finale de DINO pré-entraîné, gelée (protocole de train_linear_head.py ;
    #                 teacher entraîné avec layernorm: false)
    #   trainable   : LayerNorm initialisée à neuf, entraînée avec la projection
    #   none        : pas de LayerNorm (z déjà normalisés)
    if t["norm"] == "frozen_dino":
        import timm
        norm = timm.create_model(m["name"], pretrained=True).norm
        for p in norm.parameters():
            p.requires_grad = False
    elif t["norm"] == "trainable":
        norm = nn.LayerNorm(m["emb_dim"])
    elif t["norm"] == "none":
        norm = nn.Identity()
    else:
        raise ValueError(f"training.norm doit valoir 'frozen_dino', 'trainable' ou 'none', reçu : {t['norm']!r}")
    linear_head = nn.Sequential(norm, nn.Linear(m["emb_dim"], t["num_classes"])).to(device).train()

    # SGD sur la tête seule ; warmup linéaire puis cosinus, avancé à chaque epoch
    optimizer = torch.optim.SGD([p for p in linear_head.parameters() if p.requires_grad],
                                lr=float(t["lr"]), momentum=float(t["momentum"]),
                                weight_decay=float(t["weight_decay"]), nesterov=t["nesterov"])
    scheduler = SequentialLR(
        optimizer,
        schedulers=[LinearLR(optimizer, start_factor=float(t["warmup_start_factor"]),
                             total_iters=t["warmup_epochs"]),
                    CosineAnnealingLR(optimizer, T_max=t["epochs"] - t["warmup_epochs"])],
        milestones=[t["warmup_epochs"]],
    )
    criterion = nn.CrossEntropyLoss()

    @torch.no_grad()
    def evaluate(max_batches=None, all_views=False):
        """Loss et top-1 (%). Une vue au hasard par image, ou toutes les vues (test final)."""
        linear_head.eval()
        loss_sum, correct, total = 0.0, 0, 0
        for i, (zs, _, _, labels) in enumerate(val_loader):
            if max_batches is not None and i >= max_batches:
                break
            zs, labels = zs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if all_views:
                B, V, D = zs.shape
                z, labels = zs.reshape(B * V, D), labels.repeat_interleave(V)
            else:
                z = random_view(zs)
            out = linear_head(z.float())
            loss_sum += criterion(out, labels).item() * labels.numel()
            correct += (out.argmax(1) == labels).sum().item()
            total += labels.numel()
        linear_head.train()
        return loss_sum / total, 100.0 * correct / total

    def save(epoch, batch):
        torch.save({"epoch": epoch, "batch": batch, "classifier": linear_head.state_dict(),
                    "history": history}, ckpt_path)
        pd.DataFrame(history).to_csv(log_path, index=False)

    # ── entraînement ─────────────────────────────────────────────────────
    history = {"epoch": [], "batch": [], "train_loss": [], "val_loss": [], "val_top1": []}
    for epoch in range(t["epochs"]):
        running_loss = torch.zeros((), device=device)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{t['epochs']}")
        for batch_idx, (zs, _, _, labels) in enumerate(pbar):
            zs, labels = zs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            features = random_view(zs)

            loss = criterion(linear_head(features.float()), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach()          # pas de .item() à chaque itération

            if (batch_idx + 1) % t["log_interval"] == 0:
                train_loss = running_loss.item() / t["log_interval"]
                running_loss.zero_()
                val_loss, val_top1 = evaluate(max_batches=t["val_batches"])
                pbar.set_postfix({"loss": f"{train_loss:.4f}", "top1": f"{val_top1:.2f}%"})
                for k, v in zip(history, (epoch + 1, batch_idx + 1, train_loss, val_loss, val_top1)):
                    history[k].append(v)
                pd.DataFrame(history).to_csv(log_path, index=False)

        if (epoch + 1) % t["checkpoint_every"] == 0:
            save(epoch, len(train_loader))
        scheduler.step()

    # ── test final sur toute la base : toutes les vues de chaque image ───
    # (même espérance qu'une vue au hasard, variance bien plus faible)
    if t["final_full_val"]:
        val_loss, val_top1 = evaluate(all_views=True)
        print(f"Test complet : loss={val_loss:.4f} | top-1={val_top1:.2f}% "
              f"({len(val_set)} images x {n_views_val} vues)")
        for k, v in zip(history, (t["epochs"], -1, float("nan"), val_loss, val_top1)):
            history[k].append(v)
    save(t["epochs"] - 1, len(train_loader))
    print(f"✅ Terminé : {log_path}")


if __name__ == "__main__":
    main()
