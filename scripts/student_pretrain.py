"""Pré-entraînement auto-encodeur du backbone ViT, from scratch (1re passe avant
train_teacher_student_autoencoder.py).

ViT de base + 4 CLS_decoder seulement : ni token y, ni modèle inverse, ni teacher.
Une vue par image (niveau aléatoire si random_levels, comme le teacher-student), centre ~ N(0, std_max / zoom) fixe (pas de curriculum),
loss = somme sur les niveaux actifs de la MSE entre l'imagette 64 x 64 et sa reconstruction depuis le CLS.
Sauvegarde : {save_dir}/{run_name}_pretrain_checkpoint.pt (clés "backbone" et "decoders"),
à donner ensuite à model.pretrained_backbone de teacher_student_autoencoder.yaml.

Exemple (depuis S3C/scripts/) :
  nice python student_pretrain.py --config ../configs/student_pretrain.yaml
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

    import timm
    import torch.nn as nn
    from s3c.models.foveated_vit import build_foveated_pos_embed
    from s3c.models.heads import CLS_decoder
    from s3c.utils.training import pretrain_autoencoder

    m, d, t = cfg["model"], cfg["data"], cfg["training"]
    if m["transform"] != "fovea":
        raise ValueError(f"pré-entraînement auto-encodeur : model.transform doit valoir 'fovea', reçu : {m['transform']!r}")
    run_name = str(t["run_name"]) if t["run_name"] else datetime.now().strftime("%Y%m%d")

    save_dir = Path(t["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / f"{run_name}_pretrain_config.yaml", "w") as f:
        yaml.dump(cfg, f, sort_keys=False)

    # même construction du ViT que train_teacher_student_autoencoder.py (pos embed fovéal compris)
    base_model = timm.create_model(m["name"], pretrained=m["pretrained"])
    base_model.patch_embed.strict_img_size = False
    build_foveated_pos_embed(
        base_model,
        base_img_size         = m["img_size"],
        patch_size            = m["patch_size"],
        mosaic_sub_patch_grid = m["mosaic_sub_patch_grid"],
        scales                = m["scales"],
    )
    decoders = nn.ModuleList([
        CLS_decoder(emb_dim=m["emb_dim"], hidden_dim=m["decoder_hidden_dim"]) for _ in m["scales"]
    ])

    pretrain_autoencoder(
        vit               = base_model,
        decoders          = decoders,
        std               = float(t["std_max"]) / t["zoom"],   # sigma final de teacher_student, fixe
        zoom              = t["zoom"],
        transform         = m["transform"],
        resolution        = m["mosaic_size"],
        layernorm         = m["layernorm"],
        random_levels     = t["random_levels"],
        drop_inactive     = t.get("drop_inactive", False),
        n_levels          = len(m["scales"]),
        train_dir         = d["train_dir"],
        val_dir           = d["val_dir"],
        num_workers       = d["num_workers"],
        limit             = d["limit"],
        batch_size        = t["batch_size"],
        device            = t["device"],
        epochs            = t["epochs"],
        lr                = float(t["lr"]),
        weight_decay      = float(t["weight_decay"]),
        warmup_epochs     = t["warmup_epochs"],
        alpha             = float(t["alpha"]),
        log_interval      = t["log_interval"],
        val_batches       = t["val_batches"],
        save_dir          = str(save_dir),
        run_name          = run_name,
        resume_checkpoint = t["resume_checkpoint"],
    )


if __name__ == "__main__":
    main()
