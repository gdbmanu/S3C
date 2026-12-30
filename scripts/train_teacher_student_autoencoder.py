"""Teacher-student « auto-encodeur » : teacher EMA du student, initialisé au backbone pré-entraîné.

  z1, z2 = student(vue 1, y)   (vue 1 avec random_levels) ; z1', z2' = CLS du teacher sur les vues 1 et 2
  L1 = MSE(z1, z1') + somme sur les niveaux actifs de la vue 1 de MSE(CLS_decoder_q(z1), imagette q)
  L2 = MSE(z2, z2')  (forward) ;  L3 = MSE(mlp(z1, z2'), y)  (inverse) ;  loss = L1 + L2 + L3
  training.detach_patches_warmup : pendant le warmup, L2 n'entraîne que la branche y (patch tokens détachés).
Curriculum sur sigma et start_center comme dans le teacher-student. Voir train_ts_autoencoder.

model.pretrained_backbone : checkpoint de student_pretrain.py (backbone + décodeurs) ; le backbone apprend à
lr x training.backbone_lr_scale_finetuning, les décodeurs restent figés (training.freeze_decoders) ;
la branche forward (cross-attention) et le modèle inverse restent à training.lr.

Exemple (depuis S3C/scripts/) :
  nice python train_teacher_student_autoencoder.py --config ../configs/teacher_student_autoencoder.yaml
"""
import argparse
from pathlib import Path
from datetime import datetime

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
    import timm
    import torch
    import torch.nn as nn
    from s3c.models.foveated_vit import build_foveated_pos_embed
    from s3c.models.heads import ShiftPredictor, CLS_decoder
    from s3c.utils.training import train_ts_autoencoder

    m, d, t = cfg["model"], cfg["data"], cfg["training"]
    if m["transform"] != "fovea":
        raise ValueError(f"auto-encodeur : model.transform doit valoir 'fovea', reçu : {m['transform']!r}")
    run_name = str(t["run_name"]) if t["run_name"] else datetime.now().strftime("%Y%m%d")
    device = t["device"]

    # ── sauvegarde de la config effectivement utilisée ───────────────────
    save_dir = Path(t["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / f"{run_name}_config.yaml", "w") as f:
        yaml.dump(cfg, f, sort_keys=False)

    # ── modèle : même construction que train_teacher_student.py ──────────
    base_model = timm.create_model(m["name"], pretrained=m["pretrained"])   # pretrained: false -> from scratch
    base_model.patch_embed.strict_img_size = False
    build_foveated_pos_embed(
        base_model,
        base_img_size         = m["img_size"],
        patch_size            = m["patch_size"],
        mosaic_sub_patch_grid = m["mosaic_sub_patch_grid"],
        scales                = m["scales"],
    )

    mlp = ShiftPredictor(
        emb_dim    = m["emb_dim"],
        hidden_dim = m["head_hidden_dim"],
    ).to(device)

    # un décodeur par niveau, dans l'ordre de la mosaïque : [global, intermédiaire, péri-fovéal, fovéal]
    decoders = nn.ModuleList([
        CLS_decoder(emb_dim=m["emb_dim"], hidden_dim=m["decoder_hidden_dim"]) for _ in m["scales"]
    ])

    # ── backbone et décodeurs pré-entraînés (student_pretrain.py) ─────────
    alpha = float(t["alpha"])
    backbone_lr_scale = float(t["backbone_lr_scale"])
    freeze_decoders = False
    if m.get("pretrained_backbone"):
        ckpt = torch.load(m["pretrained_backbone"], map_location="cpu")
        if ckpt.get("layernorm", False) != m["layernorm"]:
            raise ValueError(f"pré-entraînement layernorm={ckpt.get('layernorm')}, config layernorm={m['layernorm']}")
        base_model.load_state_dict(ckpt["backbone"])
        decoders.load_state_dict(ckpt["decoders"])
        backbone_lr_scale = float(t["backbone_lr_scale_finetuning"])   # backbone plus rigide
        freeze_decoders = bool(t.get("freeze_decoders", True))          # têtes de L1 figées
        print(f"Backbone et décodeurs chargés depuis {m['pretrained_backbone']} ; "
              f"lr backbone = {backbone_lr_scale * float(t['lr']):.1e} ; "
              f"décodeurs {'figés' if freeze_decoders else f'à {alpha:.1e}'}")
        del ckpt

    data_kwargs = dict(
        transform     = m["transform"],
        resolution    = m["mosaic_size"],
        num_workers   = d["num_workers"],
        limit         = d["limit"],
        n_levels      = len(m["scales"]),
        random_levels = t["random_levels"],
        fixed_level   = t["fixed_level"],
        zoom          = t["zoom"],
    )

    # ── entraînement ─────────────────────────────────────────────────────
    train_ts_autoencoder(
        dino_model        = base_model,
        mlp               = mlp,
        decoders          = decoders,
        std_min           = float(t["std_min"]) / t["zoom"],
        std_max           = float(t["std_max"]) / t["zoom"],
        data_kwargs       = data_kwargs,
        start_center      = t["start_center"],
        layernorm         = m["layernorm"],
        ablation          = m["ablation"],
        patch_only        = m.get("patch_only", False),
        drop_inactive     = t.get("drop_inactive", False),
        grad_checkpoint   = t.get("grad_checkpoint", False),
        ema_momentum      = float(t["ema_momentum"]),
        detach_patches_warmup = t.get("detach_patches_warmup", False),
        std_warn_drop     = float(t.get("std_warn_drop", 0.6)),
        train_dir         = d["train_dir"],
        val_dir           = d["val_dir"],
        batch_size        = t["batch_size"],
        device            = device,
        epochs            = t["epochs"],
        lr                = float(t["lr"]),
        weight_decay      = float(t["weight_decay"]),
        warmup_epochs     = t["warmup_epochs"],
        backbone_lr_scale = backbone_lr_scale,
        head_lr_scale     = float(t["head_lr_scale"]),
        alpha             = alpha,
        freeze_decoders   = freeze_decoders,
        log_interval      = t["log_interval"],
        val_batches       = t["val_batches"],
        save_dir          = str(save_dir),
        run_name          = run_name,
        resume_checkpoint = t["resume_checkpoint"],
    )


if __name__ == "__main__":
    main()
