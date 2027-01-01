"""Classification ImageNet par k plus proches voisins (k-NN) sur le CLS d'un encodeur.

Protocole de DINO (k-NN pondéré) : CLS normalisés (L2), similarité cosinus, les k voisins les plus
proches votent avec un poids exp(sim / T). Une seule vue centrée par image, information complète
(mosaïque fovéale ou flat, comme la validation des entraînements), sans la norme finale du ViT si la
config a layernorm: false. Les mêmes images (tirées avec --seed) servent à tous les modèles.

Encodeurs acceptés (--encoder) :
  student : flux image du student (checkpoints teacher-student, SSL, auto-encodeur)
  teacher : clé "teacher" (EMA, ou copie du student pour le SSL)
  auto    : student s'il existe, sinon backbone (pré-entraînement student_pretrain.py)
--dino : DINO ViT-B/8 d'origine (référence), avec la config --config.

La config est lue à côté du checkpoint (<run>_config.yaml), sauf --config. Les résultats sont ajoutés
à <run>_knn.csv, à côté du checkpoint (ou à --out). Un checkpoint en cours d'écriture peut être lu
pendant le run (sauvegarde atomique).

Exemples (depuis S3C/scripts/) :
  python eval_knn.py --checkpoint ../checkpoints/checkpoints_teacher_student_SSL/20261215_checkpoint.pt
  python eval_knn.py --checkpoint ../checkpoints/checkpoints_ts_autoencoder/20261231_checkpoint.pt --encoder teacher
  python eval_knn.py --dino --config ../configs/teacher_student.yaml
  python eval_knn.py --checkpoint A_checkpoint.pt B_checkpoint.pt --train-per-class 20 --val-per-class 5
"""
import argparse
import csv
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from s3c.utils.config import load_config


def class_subset(dataset, per_class, seed):
    """Indices de per_class images par classe (toutes si per_class <= 0), tirés avec seed."""
    targets = np.array([t for _, t in dataset.base_dataset.samples])
    if per_class <= 0:
        return np.arange(len(targets))
    rng = np.random.default_rng(seed)
    idx = [rng.permutation(np.flatnonzero(targets == c))[:per_class] for c in np.unique(targets)]
    return np.sort(np.concatenate(idx))


def build_vit(m, pretrained):
    import timm
    from s3c.models.foveated_vit import build_foveated_pos_embed, build_flat_pos_embed
    vit = timm.create_model(m["name"], pretrained=pretrained)
    vit.patch_embed.strict_img_size = False
    if m["transform"] == "fovea":
        build_foveated_pos_embed(vit, base_img_size=m["img_size"], patch_size=m["patch_size"],
                                 mosaic_sub_patch_grid=m["mosaic_sub_patch_grid"], scales=m["scales"])
    else:
        build_flat_pos_embed(vit, base_img_size=m["img_size"], patch_size=m["patch_size"],
                             dest_image_size=m["mosaic_size"])
    return vit


def load_encoder(ckpt_path, m, encoder):
    """ViT timm portant les poids de l'encodeur demandé, et une description."""
    from s3c.models.student_teacher import StudentWithYPredictor, copy_student_to_vit
    vit = build_vit(m, pretrained=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if encoder == "auto":
        encoder = "student" if "student" in ckpt else "backbone"
    if encoder not in ckpt:
        raise KeyError(f"{ckpt_path} : pas de clé {encoder!r} (clés : {sorted(ckpt)})")
    if encoder == "student":
        student = StudentWithYPredictor(deepcopy(vit), patch_only=ckpt.get("patch_only", False))
        student.load_state_dict(ckpt["student"])
        copy_student_to_vit(student, vit)
    else:                                            # teacher ou backbone : state_dict d'un ViT timm
        missing, unexpected = vit.load_state_dict(ckpt[encoder], strict=False)
        bad = [k for k in missing + unexpected if not k.startswith("norm.")]   # norme finale parfois absente
        if bad:
            raise RuntimeError(f"clés incompatibles pour {encoder!r} : {bad[:5]}")
    where = f"epoch {ckpt['epoch'] + 1}, batch {ckpt['batch']}" if "epoch" in ckpt else ""
    return vit, encoder, ckpt.get("epoch", -1) + 1, ckpt.get("batch", -1), where


@torch.inference_mode()
def features(vit, loader, layernorm, device, amp):
    from s3c.models.student_teacher import vit_forward_tokens
    vit = vit.to(device).eval()
    if not layernorm:
        vit.norm = nn.Identity()                     # CLS sans la norme finale, comme pendant l'entraînement
    feats, labels = [], []
    for img, lab in tqdm(loader, desc="  features", leave=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            z = vit_forward_tokens(vit, img.to(device, non_blocking=True))[:, 0]
        feats.append(F.normalize(z.float(), dim=1).half())
        labels.append(lab.to(device))
    return torch.cat(feats), torch.cat(labels)


@torch.inference_mode()
def knn(train_f, train_y, val_f, val_y, ks, temperature, n_classes, chunk=256):
    """k-NN pondéré de DINO : {k: (top-1, top-5)} en %."""
    kmax = max(ks)
    hits = {k: [0, 0] for k in ks}
    for i in range(0, len(val_f), chunk):
        sim = val_f[i:i + chunk].float() @ train_f.float().T               # (b, N)
        s, j = sim.topk(kmax, dim=1)
        w = (s / temperature).exp()
        y = train_y[j]                                                     # (b, kmax)
        for k in ks:
            votes = torch.zeros(len(y), n_classes, device=y.device)
            votes.scatter_add_(1, y[:, :k], w[:, :k])
            top = votes.topk(min(5, n_classes), dim=1).indices
            truth = val_y[i:i + chunk, None]
            hits[k][0] += (top[:, :1] == truth).sum().item()
            hits[k][1] += (top == truth).any(1).sum().item()
    return {k: (100 * h1 / len(val_f), 100 * h5 / len(val_f)) for k, (h1, h5) in hits.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", nargs="*", default=[], help="un ou plusieurs <run>_checkpoint.pt")
    p.add_argument("--dino", action="store_true", help="évaluer aussi DINO ViT-B/8 d'origine (référence)")
    p.add_argument("--encoder", default="auto", choices=["auto", "student", "teacher"])
    p.add_argument("--config", help="config (défaut : <run>_config.yaml à côté du checkpoint)")
    p.add_argument("--train-dir", help="défaut : data.train_dir de la config")
    p.add_argument("--val-dir", help="défaut : data.val_dir de la config")
    p.add_argument("--train-per-class", type=int, default=50, help="images de référence par classe (<= 0 : toutes)")
    p.add_argument("--val-per-class", type=int, default=10, help="images évaluées par classe (<= 0 : toutes)")
    p.add_argument("--k", type=int, nargs="+", default=[10, 20, 100, 200])
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="CSV de résultats (défaut : <run>_knn.csv à côté du checkpoint)")
    args = p.parse_args()
    if not args.checkpoint and not args.dino:
        p.error("donner --checkpoint et/ou --dino")
    if args.dino and not args.config and not args.checkpoint:
        p.error("--dino seul demande --config")

    from s3c.data.datasets import FoveatedSingleDataset

    def config_for(ckpt):
        if args.config:
            return load_config(args.config)
        path = Path(ckpt)
        run = path.name[: -len("_checkpoint.pt")] if path.name.endswith("_checkpoint.pt") else path.stem
        return load_config(str(path.with_name(f"{run}_config.yaml")))

    jobs = [("dino", None)] if args.dino else []
    jobs += [("ckpt", c) for c in args.checkpoint]
    cfg0 = config_for(args.checkpoint[0]) if args.checkpoint else load_config(args.config)
    m0, d0, t0 = cfg0["model"], cfg0["data"], cfg0["training"]
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    amp = device.startswith("cuda")

    # données : une vue centrée par image, information complète ; mêmes images pour tous les modèles
    def dataset(root):
        return FoveatedSingleDataset(str(Path(root).expanduser()), zoom=t0["zoom"], transform=m0["transform"],
                                     output_size=m0["mosaic_size"], level=None)
    train_ds, val_ds = dataset(args.train_dir or d0["train_dir"]), dataset(args.val_dir or d0["val_dir"])
    n_classes = len(train_ds.base_dataset.classes)
    train_idx = class_subset(train_ds, args.train_per_class, args.seed)
    val_idx = class_subset(val_ds, args.val_per_class, args.seed + 1)
    loader = lambda ds, idx: DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                                        num_workers=args.num_workers, pin_memory=amp)
    print(f"{n_classes} classes | référence : {len(train_idx)} images | évaluation : {len(val_idx)} images | "
          f"transform {m0['transform']}, zoom {t0['zoom']} | k = {args.k}, T = {args.temperature}")

    for kind, ckpt in jobs:
        if kind == "dino":
            cfg = cfg0
            vit, encoder, epoch, batch, where, name = build_vit(cfg["model"], True), "dino", 0, 0, "", "DINO"
            if args.out:
                out = Path(args.out)
            else:
                out = (Path(args.checkpoint[0]).parent if args.checkpoint else Path(".")) / "dino_knn.csv"
        else:
            cfg = config_for(ckpt)
            if (cfg["model"]["transform"], cfg["model"]["mosaic_size"]) != (m0["transform"], m0["mosaic_size"]):
                raise ValueError(f"{ckpt} : transform ou mosaic_size différents du premier modèle")
            vit, encoder, epoch, batch, where = load_encoder(ckpt, cfg["model"], args.encoder)
            path = Path(ckpt)
            name = path.name.replace("_checkpoint.pt", "")
            out = Path(args.out) if args.out else path.with_name(f"{name}_knn.csv")
        layernorm = cfg["model"]["layernorm"]
        print(f"\n== {name} ({encoder}{', ' + where if where else ''}, layernorm={layernorm})")
        train_f, train_y = features(vit, loader(train_ds, train_idx), layernorm, device, amp)
        val_f, val_y = features(vit, loader(val_ds, val_idx), layernorm, device, amp)
        res = knn(train_f, train_y, val_f, val_y, args.k, args.temperature, n_classes)
        for k, (top1, top5) in res.items():
            print(f"  k = {k:>3} : top-1 {top1:5.2f} %   top-5 {top5:5.2f} %")
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["date", "checkpoint", "encoder", "epoch", "batch", "k", "temperature",
                            "train_per_class", "val_per_class", "n_train", "n_val", "top1", "top5"])
            for k, (top1, top5) in res.items():
                w.writerow([datetime.now().isoformat(timespec="seconds"), ckpt or "dino", encoder, epoch, batch,
                            k, args.temperature, args.train_per_class, args.val_per_class,
                            len(train_idx), len(val_idx), f"{top1:.2f}", f"{top5:.2f}"])
        print(f"  résultats ajoutés à {out}")
        del vit, train_f, val_f
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
