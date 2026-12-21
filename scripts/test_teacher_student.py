"""Évaluation (test seul) d'un modèle teacher-student entraîné par train_teacher_student.py.

Un seul passage sur la base de validation/test, sans entraînement. Mesure :
  - forward  : MSE(z2_pred, z2)            -> modèle forward (L2 dans l'article, val_loss_1 dans les logs)
  - baseline : MSE(z1_teacher, z2)          -> prédicteur "rien ne bouge" (ignore le déplacement)
  - shuffled : MSE(z2_pred(a permuté), z2)  -> prédicteur avec une action tirée d'une autre image du batch
  - inverse  : MSE(a_pred, a)               -> modèle inverse (L3, val_loss_2)
  - consist. : MSE(z1, z1_teacher)          -> consistance student/teacher (L1, val_loss_3)
et les variances totales Var(z2) et Var(a), pour normaliser les erreurs (1 - R²).

Exemple :
  python scripts/test_teacher_student.py --config configs/teacher_student.yaml \
      --checkpoint ../checkpoints/checkpoints_teacher_student/20261016_checkpoint.pt
  python scripts/test_teacher_student.py --config configs/teacher_student_flat.yaml \
      --checkpoint ../checkpoints/checkpoints_teacher_student_flat/20261022_checkpoint.pt data.limit=500
"""
import argparse
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import yaml

from s3c.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="config utilisée pour l'entraînement")
    parser.add_argument("--checkpoint", required=True, help="<run>_checkpoint.pt produit par train_teacher_student.py")
    parser.add_argument("--std", type=float, default=None,
                        help="amplitude des saccades ; défaut : std_max / zoom (valeur de la dernière epoch)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", action="store_true", help="autocast float16 (plus rapide, défaut : fp32 comme la validation)")
    parser.add_argument("overrides", nargs="*", help="ex: training.start_center=false data.limit=500")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    print(yaml.dump(cfg, sort_keys=False))

    ckpt_path = Path(args.checkpoint).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint introuvable : {ckpt_path}")

    # imports locaux après lecture de la config
    import numpy as np
    import pandas as pd
    import timm
    import torch
    import torch.nn as nn
    from tqdm import tqdm
    from s3c.models.foveated_vit import build_foveated_pos_embed, build_flat_pos_embed
    from s3c.models.heads import ShiftPredictor
    from s3c.models.student_teacher import StudentWithYPredictor
    from s3c.data.datasets import make_pair_dataloader

    m, d, t = cfg["model"], cfg["data"], cfg["training"]
    transform = m["transform"]
    if transform not in ("fovea", "flat"):
        raise ValueError(f"model.transform doit valoir 'fovea' ou 'flat', reçu : {transform!r}")
    device = t["device"]
    layernorm = m["layernorm"]
    std = args.std if args.std is not None else float(t["std_max"]) / t["zoom"]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ── nom du run et dossier de sortie : le dossier du checkpoint ───────
    suffix = "_checkpoint.pt"
    run = ckpt_path.name[: -len(suffix)] if ckpt_path.name.endswith(suffix) else ckpt_path.stem
    test_name = f"{run}_test_{datetime.now().strftime('%Y%m%d')}"
    save_dir = ckpt_path.parent

    # ── backbone : identique à train_teacher_student.py ──────────────────
    base_model = timm.create_model(m["name"], pretrained=False)   # poids lus dans le checkpoint
    base_model.patch_embed.strict_img_size = False
    if transform == "fovea":
        build_foveated_pos_embed(
            base_model,
            base_img_size         = m["img_size"],
            patch_size            = m["patch_size"],
            mosaic_sub_patch_grid = m["mosaic_sub_patch_grid"],
            scales                = m["scales"],
        )
    else:  # "flat"
        build_flat_pos_embed(
            base_model,
            base_img_size   = m["img_size"],
            patch_size      = m["patch_size"],
            dest_image_size = m["mosaic_size"],
        )

    # ── student / teacher / modèle inverse : même construction qu'à l'entraînement ──
    ckpt = torch.load(ckpt_path, map_location="cpu")
    # patch_only lu dans le checkpoint (absent des anciens checkpoints -> False, comme à leur entraînement)
    patch_only = ckpt.get("patch_only", False)
    student = StudentWithYPredictor(deepcopy(base_model), patch_only=patch_only)
    teacher = deepcopy(base_model)
    if not layernorm:
        teacher.norm = nn.Identity()
    mlp = ShiftPredictor(emb_dim=m["emb_dim"], hidden_dim=m["head_hidden_dim"])

    student.load_state_dict(ckpt["student"])
    teacher.load_state_dict(ckpt["teacher"])
    mlp.load_state_dict(ckpt["mlp"])
    print(f"Checkpoint chargé : {ckpt_path.name} (epoch {ckpt['epoch'] + 1}, batch {ckpt['batch']}, patch_only={patch_only})")
    del ckpt

    student, teacher, mlp = student.to(device).eval(), teacher.to(device).eval(), mlp.to(device).eval()
    for p in [*student.parameters(), *teacher.parameters(), *mlp.parameters()]:
        p.requires_grad = False

    # ── données : comme le val_loader de l'entraînement ──────────────────
    test_loader = make_pair_dataloader(
        str(Path(d["val_dir"]).expanduser()),
        std,
        zoom          = t["zoom"],
        start_center  = t["start_center"],
        batch_size    = t["batch_size"],
        num_workers   = d["num_workers"],
        limit         = d["limit"],
        transform     = transform,
        resolution    = m["mosaic_size"],
        n_levels      = len(m["scales"]),
        random_levels = False,
        fixed_level   = t["fixed_level"],
    )
    print(f"Test : {len(test_loader.dataset)} images, std={std:.4f}, start_center={t['start_center']}")

    # ── passage unique ───────────────────────────────────────────────────
    def mse_per_sample(a, b):
        return ((a.float() - b.float()) ** 2).mean(dim=-1).cpu()

    errors = {k: [] for k in ("forward", "baseline", "shuffled", "inverse", "consistency")}
    # moments pour les variances totales (moyenne sur les dimensions de la variance par dimension)
    n = 0
    z2_sum = z2_sq = a_sum = a_sq = 0.0

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
        for img1, img2, a in tqdm(test_loader, desc="Test"):
            img1, img2, a = img1.to(device), img2.to(device), a.to(device).float()

            z1_teacher = teacher.forward_features(img1)[:, 0, :].float()
            z2 = teacher.forward_features(img2)[:, 0, :].float()
            z1, z2_pred = student(img1, a, layernorm=layernorm)
            a_pred = mlp(z1.float(), z2)

            # action d'une autre image du batch (permutation sans point fixe)
            a_shuf = a.roll(1, dims=0)
            _, z2_pred_shuf = student(img1, a_shuf, layernorm=layernorm)

            errors["forward"].append(mse_per_sample(z2_pred, z2))
            errors["baseline"].append(mse_per_sample(z1_teacher, z2))
            errors["shuffled"].append(mse_per_sample(z2_pred_shuf, z2))
            errors["inverse"].append(mse_per_sample(a_pred, a))
            errors["consistency"].append(mse_per_sample(z1, z1_teacher))

            n += z2.shape[0]
            z2_sum = z2_sum + z2.double().sum(0)
            z2_sq = z2_sq + (z2.double() ** 2).sum(0)
            a_sum = a_sum + a.double().sum(0)
            a_sq = a_sq + (a.double() ** 2).sum(0)

    var_z2 = (z2_sq / n - (z2_sum / n) ** 2).mean().item()
    var_a = (a_sq / n - (a_sum / n) ** 2).mean().item()

    # ── résumé ───────────────────────────────────────────────────────────
    rows = []
    for k, v in errors.items():
        v = torch.cat(v).double()
        mean, sd = v.mean().item(), v.std().item()
        ref = var_a if k == "inverse" else (var_z2 if k != "consistency" else float("nan"))
        rows.append({
            "metric": k, "mse": mean, "sd": sd, "sem": sd / np.sqrt(len(v)),
            "normalized": mean / ref, "n": len(v),
        })
    summary = pd.DataFrame(rows)
    print(f"\nVar(z2) = {var_z2:.5f}   Var(a) = {var_a:.5f}   (normalized = mse / variance = 1 - R²)")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    out_csv = save_dir / f"{test_name}_results.csv"
    summary.assign(var_z2=var_z2, var_a=var_a, std=std, start_center=t["start_center"],
                   transform=transform, checkpoint=ckpt_path.name).to_csv(out_csv, index=False)
    with open(save_dir / f"{test_name}_config.yaml", "w") as f:
        yaml.dump({**cfg, "test": {"checkpoint": str(ckpt_path), "std": std, "seed": args.seed,
                                   "amp": args.amp}}, f, sort_keys=False)
    print(f"\nRésultats : {out_csv}")


if __name__ == "__main__":
    main()
