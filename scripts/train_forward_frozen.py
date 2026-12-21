"""Entraînement « forward pur » : backbone DINO gelé, seule la branche y du student apprend.

Variante de train_teacher_student.py où :
  - le backbone n'est jamais modifié : la branche image du student (patch_embed, pos_embed, attn_x, mlp_x,
    norm*_x, norm) et le teacher restent égaux aux poids DINO d'origine -> pas d'EMA ;
  - la loss de consistance L1 (z1 vs z1 teacher) est inutile (les deux branches image sont identiques) ;
  - le modèle inverse (L3, ShiftPredictor) n'est pas entraîné ;
  - seule la loss forward L2 = MSE(z2_pred, z2_teacher) est optimisée, sur la branche y :
    y_proj, norm_y, et dans chaque bloc norm1_y, norm2_y, mlp_y, cross_attn.

Optimisations par rapport au script complet :
  - pas de passage teacher sur la vue 1 : un seul passage teacher (vue 2, inference_mode) ;
  - training.drop_inactive (hérité de teacher_student.yaml) : niveaux inactifs de la vue 1 retirés (tokens),
    un niveau aléatoire par batch, au lieu d'être mis à zéro dans les pixels ;
  - la branche image du student n'a aucun paramètre entraînable et son entrée ne requiert pas de gradient :
    autograd ne garde aucune activation pour elle, la rétropropagation ne traverse que la branche y ;
  - l'optimiseur ne contient que les paramètres de la branche y.

Compatibilité : le checkpoint garde les clés student / teacher / mlp / epoch / batch / history
(le mlp sauvé est non entraîné : la métrique « inverse » de test_teacher_student.py n'a pas de sens ici),
plus frozen_backbone=True. Le CSV garde les colonnes de plot_training_log.py :
  loss_1 = alignement forward (la seule optimisée), loss_2 / loss_3 = NaN (non calculées),
  val_baseline = MSE(z1_teacher, z2), prédicteur « rien ne bouge » (référence pour loss_1).

Exemple :
  python scripts/train_forward_frozen.py --config configs/forward_frozen.yaml
  python scripts/train_forward_frozen.py --config configs/forward_frozen.yaml training.epochs=5 data.limit=2000
"""
import argparse
import math
import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import yaml

from s3c.utils.config import load_config


def y_branch_parameters(student):
    """Paramètres de la branche y (les seuls entraînés)."""
    params = list(student.y_proj.parameters()) + list(student.norm_y.parameters())
    for blk in student.blocks:
        for mod in (blk.norm1_y, blk.norm2_y, blk.mlp_y, blk.cross_attn):
            params += list(mod.parameters())
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="ex: training.epochs=50")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    print(yaml.dump(cfg, sort_keys=False))

    # imports locaux après lecture de la config
    import pandas as pd
    import timm
    import torch
    import torch.nn as nn
    from torch.optim.lr_scheduler import LinearLR
    from tqdm import tqdm
    from s3c.models.foveated_vit import build_foveated_pos_embed, build_flat_pos_embed
    from s3c.models.heads import ShiftPredictor
    from s3c.models.student_teacher import StudentWithYPredictor, active_token_index
    from s3c.data.datasets import make_pair_dataloader

    m, d, t = cfg["model"], cfg["data"], cfg["training"]
    transform = m["transform"]
    if transform not in ("fovea", "flat"):
        raise ValueError(f"model.transform doit valoir 'fovea' ou 'flat', reçu : {transform!r}")
    run_name = str(t["run_name"]) if t["run_name"] else datetime.now().strftime("%Y%m%d") + "_frozen"
    device = t["device"]
    layernorm = m["layernorm"]
    epochs, log_interval, val_batches = t["epochs"], t["log_interval"], t["val_batches"]

    save_dir = Path(t["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / f"{run_name}_config.yaml", "w") as f:
        yaml.dump(cfg, f, sort_keys=False)
    ckpt_path = str(save_dir / f"{run_name}_checkpoint.pt")
    optim_path = str(save_dir / f"{run_name}_checkpoint_optim.pt")
    log_path = save_dir / f"{run_name}_training_log.csv"

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ── modèles : même construction que train_teacher_student.py ─────────
    base_model = timm.create_model(m["name"], pretrained=m["pretrained"])
    base_model.patch_embed.strict_img_size = False
    if transform == "fovea":
        build_foveated_pos_embed(base_model, base_img_size=m["img_size"], patch_size=m["patch_size"],
                                 mosaic_sub_patch_grid=m["mosaic_sub_patch_grid"], scales=m["scales"])
    else:
        build_flat_pos_embed(base_model, base_img_size=m["img_size"], patch_size=m["patch_size"],
                             dest_image_size=m["mosaic_size"])

    patch_only = m.get("patch_only", False)       # hérité de teacher_student.yaml
    student = StudentWithYPredictor(deepcopy(base_model), patch_only=patch_only).to(device)
    teacher = deepcopy(base_model).to(device).eval()
    if not layernorm:
        teacher.norm = nn.Identity()
    mlp = ShiftPredictor(emb_dim=m["emb_dim"], hidden_dim=m["head_hidden_dim"])   # non entraîné (compatibilité)
    del base_model

    # gel : tout, puis on dégèle la branche y
    for p in [*student.parameters(), *teacher.parameters(), *mlp.parameters()]:
        p.requires_grad = False
    trainable = y_branch_parameters(student)
    for p in trainable:
        p.requires_grad = True
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in student.parameters())
    print(f"Paramètres entraînables (branche y) : {n_train / 1e6:.1f} M / {n_total / 1e6:.1f} M")

    lr = float(t["lr"]) * float(t["head_lr_scale"])          # même lr que la branche y du script complet
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=float(t["weight_decay"]))
    scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=t["warmup_epochs"])
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))   # PyTorch >= 2.3
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))      # PyTorch plus ancien
    use_amp = device == "cuda"
    criterion = nn.MSELoss()

    # ── reprise ───────────────────────────────────────────────────────────
    resume_epoch, resume_batch = 0, 0
    history = {"epoch": [], "batch": [],
               "train_loss_1": [], "val_loss_1": [],
               "train_loss_2": [], "val_loss_2": [],
               "train_loss_3": [], "val_loss_3": [], "val_baseline": []}
    if t["resume_checkpoint"] is not None:
        ckpt = torch.load(t["resume_checkpoint"], map_location=device)
        if ckpt.get("patch_only", False) != patch_only:
            raise ValueError(f"Reprise incohérente : checkpoint patch_only={ckpt.get('patch_only', False)}, "
                             f"config patch_only={patch_only}")
        student.load_state_dict(ckpt["student"])
        history = ckpt["history"]
        resume_epoch, resume_batch = ckpt["epoch"], ckpt["batch"]
        del ckpt
        opt_file = str(Path(t["resume_checkpoint"]).with_name(Path(t["resume_checkpoint"]).stem + "_optim.pt"))
        opt = torch.load(opt_file, map_location=device) if os.path.exists(opt_file) else None
        if opt is not None and (opt["epoch"], opt["batch"]) == (resume_epoch, resume_batch):
            optimizer.load_state_dict(opt["optimizer"])
            scheduler.load_state_dict(opt["scheduler"])
            scaler.load_state_dict(opt["scaler"])
        else:
            print("État de l'optimiseur absent ou incohérent : optimiseur réinitialisé")
            for _ in range(resume_epoch):
                scheduler.step()
        del opt
        print(f"Reprise à l'epoch {resume_epoch + 1}, batch {resume_batch}")

    def atomic_save(obj, path):
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)

    data_kwargs = dict(transform=transform, resolution=m["mosaic_size"], num_workers=d["num_workers"],
                       limit=d["limit"], n_levels=len(m["scales"]), zoom=t["zoom"])
    std_min, std_max = float(t["std_min"]) / t["zoom"], float(t["std_max"]) / t["zoom"]

    # drop_inactive : mosaïque complète en entrée, niveau tiré par batch, tokens inactifs retirés
    drop_inactive = t.get("drop_inactive", False)
    n_levels = len(m["scales"])
    if drop_inactive and transform != "fovea":
        raise ValueError("drop_inactive n'est disponible qu'avec transform='fovea'")
    train_levels = (dict(random_levels=False, fixed_level=None) if drop_inactive
                    else dict(random_levels=t["random_levels"], fixed_level=t["fixed_level"]))

    def batch_keep(img):
        if not drop_inactive:
            return None
        level = int(torch.randint(n_levels, (1,))) if t["random_levels"] else t["fixed_level"]
        if level is None or level >= n_levels - 1:
            return None
        n_side = img.shape[-1] // student.patch_embed.patch_size[0]
        return active_token_index(level, n_side, n_levels, device=img.device)

    def teacher_cls(img):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            return teacher.forward_features(img)[:, 0, :].float()

    # ── boucle ────────────────────────────────────────────────────────────
    for epoch in range(resume_epoch, epochs):
        mult = (1 - 0.95 ** epoch) / (1 - 0.95 ** max(epochs - 1, 1))
        std = std_min + mult * (std_max - std_min)
        train_loader = make_pair_dataloader(d["train_dir"], std, start_center=t["start_center"],
                                            batch_size=t["batch_size"], **train_levels, **data_kwargs)
        val_loader = make_pair_dataloader(d["val_dir"], std, start_center=t["start_center"],
                                          batch_size=t["batch_size"], random_levels=False,
                                          fixed_level=t["fixed_level"], **data_kwargs)
        student.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} (std={std:.3f})")
        for batch_idx, (img1, img2, y_target) in enumerate(pbar):
            if epoch == resume_epoch and batch_idx < resume_batch:
                continue
            img1, img2, y_target = (img1.to(device, non_blocking=True), img2.to(device, non_blocking=True),
                                    y_target.to(device, non_blocking=True))

            z2 = teacher_cls(img2).clone()                       # clone : sortir de inference_mode
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _, z2_pred = student(img1, y_target, layernorm=layernorm, keep=batch_keep(img1))
            loss = criterion(z2_pred.float(), z2)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()

            if (batch_idx + 1) % log_interval == 0:
                train_loss = running / log_interval
                running = 0.0

                student.eval()
                val_loss = val_base = 0.0
                val_iter = iter(val_loader)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    for _ in range(val_batches):
                        v1, v2, vy = (x.to(device) for x in next(val_iter))
                        vz2 = teacher.forward_features(v2)[:, 0, :].float()
                        vz1 = teacher.forward_features(v1)[:, 0, :].float()
                        _, vz2_pred = student(v1, vy, layernorm=layernorm)
                        val_loss += criterion(vz2_pred.float(), vz2).item()
                        val_base += criterion(vz1, vz2).item()
                val_loss /= val_batches
                val_base /= val_batches
                student.train()
                pbar.set_postfix({"train": f"{train_loss:.4f}", "val": f"{val_loss:.4f}",
                                  "base": f"{val_base:.4f}"})

                for k, v in [("epoch", epoch + 1), ("batch", batch_idx + 1),
                             ("train_loss_1", train_loss), ("val_loss_1", val_loss),
                             ("train_loss_2", math.nan), ("val_loss_2", math.nan),
                             ("train_loss_3", math.nan), ("val_loss_3", math.nan),
                             ("val_baseline", val_base)]:
                    history[k].append(v)

                atomic_save({"epoch": epoch, "batch": batch_idx + 1, "frozen_backbone": True, "patch_only": patch_only,
                             "drop_inactive": drop_inactive,
                             "student": student.state_dict(), "teacher": teacher.state_dict(),
                             "mlp": mlp.state_dict(), "history": history}, ckpt_path)
                atomic_save({"epoch": epoch, "batch": batch_idx + 1, "optimizer": optimizer.state_dict(),
                             "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}, optim_path)
                pd.DataFrame(history).to_csv(log_path, index=False)

        if torch.cuda.is_available():
            print("Peak MB:", torch.cuda.max_memory_allocated() / 1024 ** 2)
            torch.cuda.reset_peak_memory_stats()
        scheduler.step()

    if os.path.exists(optim_path):
        os.remove(optim_path)
    print("✅ Entraînement terminé.")


if __name__ == "__main__":
    main()
