"""
Génère une base d'embeddings Z sur ImageNet (train et val) : pour chaque image,
n vues décalées au hasard sont encodées par le teacher (ou par DINO d'origine),
et leurs vecteurs [CLS] sont sauvés avec la position des vues.

Un seul script pour toutes les bases (remplace generate_z_database_flat, _orig,
_orig_flat et _ablat) : les paramètres viennent du fichier de config de
l'entraînement teacher-student, configs/teacher_student[_XXX].yaml.

Lancement (depuis scripts/, comme l'entraînement : les chemins relatifs du yaml
et la base data/... sont résolus depuis ce dossier) :

  python generate_z_database.py --config ../configs/teacher_student.yaml training.run_name=2026_11_25
                                                                                    # fovéal fine-tuné -> Imagenet_Z_2026_11_25
  python generate_z_database.py --config ../configs/teacher_student.yaml --orig    # fovéal, DINO d'origine
  python generate_z_database.py --config ../configs/teacher_student_flat.yaml      # uniforme fine-tuné
  python generate_z_database.py --config ../configs/teacher_student_flat.yaml --orig
  python generate_z_database.py --config ../configs/teacher_student_ablat.yaml --save-dir data/Imagenet_Z_ablat_full
  python generate_z_database.py --config ../configs/teacher_student.yaml --dry-run # vérifie sans rien calculer

Ce qui est lu dans le yaml (avec héritage de base.yaml) :
  - model.transform : "fovea" (mosaïque pyramidale, FoveatedMultiViT) ou
    "flat" (vue uniforme sous-échantillonnée, ViT timm) : choisit les
    positional embeddings, le modèle et le dataset ;
  - model.name / img_size / patch_size / mosaic_size / scales / emb_dim : le ViT ;
  - training.zoom, training.std_max : zoom des images et écart-type des
    décalages, std = std_max / zoom (0.5 / 1.5 ≈ 0.33, fin du curriculum) ;
  - training.save_dir, training.run_name : checkpoint du teacher, à savoir
    <save_dir>/<run_name>_checkpoint.pt, ou le *_checkpoint.pt le plus
    récent si run_name est null (forcer avec --checkpoint ou training.run_name=AAAAMMJJ) ;
  - data.train_dir, data.val_dir : ImageNet.
  Toute clé peut être surchargée en fin de ligne : training.run_name=20261016

Nom de la base (dans data/, sauf --save-dir) : déduit du nom du yaml, suivi
du run_name du checkpoint (sa date), pour ne pas confondre deux modèles
entraînés avec le même yaml ; "_orig" et pas de date pour --orig :
  teacher_student.yaml      + 2026_11_25_checkpoint.pt -> Imagenet_Z_2026_11_25
  teacher_student_flat.yaml + 20261022_checkpoint.pt   -> Imagenet_Z_flat_20261022
  teacher_student_XXX.yaml  + <run>_checkpoint.pt      -> Imagenet_Z_XXX_<run>
  --orig : Imagenet_Z_orig, Imagenet_Z_orig_flat, Imagenet_Z_orig_XXX
  --no-timestamp : sans la date (Imagenet_Z, Imagenet_Z_flat, ...)

Format : un fichier <base>/<split>/<synset>/<image>.pt par image, dict
{"zs": (n, 768) float16, "xs": (n,), "ys": (n,)} (vecteurs [CLS] sans
normalisation finale, positions normalisées des vues). Vues complètes
(random_levels=False), positions tirées indépendamment (start_center=False).

Reprise et complétion (par défaut) : un .pt déjà complet est sauté sans
décoder l'image ; un .pt qui a moins de vues que demandé est complété par de
nouvelles vues, ajoutées après les anciennes (--no-complete : le garder tel
quel ; --overwrite : tout régénérer). Les écritures sont atomiques : on peut
interrompre et relancer la même commande.
Attention : une base générée avec des vues dégradées (random_levels=True, par
défaut avant le 22/10) est vue comme complète ; la régénérer avec --overwrite
ou dans un autre dossier (--save-dir).

Options utiles : --n-uplet (vues par image, 30), --n-uplet-train (vues pour le
train seulement), --train-per-class (N images par classe), --splits val train,
--batch-size, --num-workers. Nécessite un GPU CUDA.
"""
import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from s3c.utils.config import load_config


# ── arguments ───────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="configs/teacher_student_XXX.yaml")
    p.add_argument("--orig", action="store_true",
                   help="poids DINO d'origine (pas de chargement du fine-tuning)")
    p.add_argument("--checkpoint", default=None,
                   help="checkpoint explicite (défaut : training.run_name, sinon le plus récent "
                        "*_checkpoint.pt de training.save_dir)")
    p.add_argument("--save-dir", default=None, help="dossier de la base (défaut : déduit du nom du yaml)")
    p.add_argument("--no-timestamp", action="store_true",
                   help="ne pas ajouter au nom de la base le run_name du checkpoint "
                        "(par défaut : 2026_11_25_checkpoint.pt -> Imagenet_Z_2026_11_25)")
    p.add_argument("--splits", nargs="+", default=["val", "train"], choices=["val", "train"],
                   help="val d'abord (petit, sert aux tests), puis train")
    p.add_argument("--n-uplet", type=int, default=30, help="vues par image")
    p.add_argument("--n-uplet-train", type=int, default=None,
                   help="vues par image pour le train (défaut : --n-uplet)")
    p.add_argument("--train-per-class", type=int, default=None,
                   help="limiter le train à N images par classe (défaut : tout)")
    p.add_argument("--overwrite", action="store_true", help="réécrire les .pt existants")
    p.add_argument("--no-complete", action="store_true",
                   help="ne pas compléter les .pt existants qui ont moins de vues que demandé")
    p.add_argument("--batch-size", type=int, default=56)
    p.add_argument("--num-workers", type=int, default=32,
                   help="le goulot est CPU (décodage JPEG + vues)")
    p.add_argument("--dry-run", action="store_true",
                   help="affiche la configuration résolue (base, checkpoint, transform) et s'arrête")
    p.add_argument("overrides", nargs="*", help="overrides de la config, ex : data.val_dir=~/data/val")
    return p.parse_args()


def database_name(config_path, orig):
    """teacher_student[_XXX].yaml -> Imagenet_Z[_orig][_XXX]"""
    stem = Path(config_path).stem
    prefix = "teacher_student"
    if not stem.startswith(prefix):
        raise ValueError(f"nom de config inattendu : {stem!r} (attendu : {prefix}[_XXX].yaml) ; "
                         f"donner --save-dir")
    suffix = stem[len(prefix):]          # "" ou "_XXX"
    return "Imagenet_Z" + ("_orig" if orig else "") + suffix


def find_checkpoint(training_cfg):
    save_dir = Path(os.path.expanduser(training_cfg["save_dir"]))
    if training_cfg.get("run_name"):
        return save_dir / f"{training_cfg['run_name']}_checkpoint.pt"
    # run_name = date, AAAAMMJJ ou AAAA_MM_JJ : on trie sans les "_" pour mêler les deux formats
    ckpts = sorted(save_dir.glob("*_checkpoint.pt"), key=lambda p: p.name.replace("_", ""))
    if not ckpts:
        raise FileNotFoundError(f"aucun *_checkpoint.pt dans {save_dir} ; donner --checkpoint")
    return ckpts[-1]


# ── modèle ──────────────────────────────────────────────────────────────────
def build_model(m, transform, checkpoint_path, device):
    import timm
    from s3c.models.foveated_vit import FoveatedMultiViT, build_foveated_pos_embed, build_flat_pos_embed

    base = timm.create_model(m["name"], pretrained=m["pretrained"])
    base.patch_embed.strict_img_size = False

    if transform == "fovea":
        build_foveated_pos_embed(base,
                                 base_img_size=m["img_size"],
                                 patch_size=m["patch_size"],
                                 mosaic_sub_patch_grid=m["mosaic_sub_patch_grid"],
                                 scales=tuple(m["scales"]))
        model = FoveatedMultiViT(base, norm=False)
        target = model.model                     # le state_dict du teacher est celui du ViT timm
    else:
        build_flat_pos_embed(base,
                             base_img_size=m["img_size"],
                             patch_size=m["patch_size"],
                             dest_image_size=m["mosaic_size"])
        model = base
        target = base

    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        print("Clés du checkpoint :", list(checkpoint.keys()))
        if "teacher" not in checkpoint:
            raise KeyError(f"Aucune clé 'teacher' trouvée dans {checkpoint_path}")
        missing, unexpected = target.load_state_dict(checkpoint["teacher"], strict=False)
        print(f"➡️ Poids chargés (teacher) : {checkpoint_path}")
        print("❗ Paramètres manquants :", missing)
        print("⚠️ Paramètres inattendus :", unexpected)
    else:
        print("➡️ Poids DINO d'origine (--orig)")

    target.norm = nn.Identity()                  # pas de normalisation en sortie !
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def encode(model, transform, imgs, embed_dim):
    """imgs : (B, V, 3, H, W) -> (B, V, D), vecteurs [CLS]"""
    if transform == "fovea":
        return model(imgs)
    B, V, C, H, W = imgs.shape
    z = model.forward_features(imgs.reshape(B * V, C, H, W))[:, 0, :]
    return z.view(B, V, embed_dim)


# ── génération ──────────────────────────────────────────────────────────────
@torch.no_grad()
def generate_embeddings(model, transform, split, dataset_raw, out_root, n_sac, zoom, std,
                        resolution, embed_dim, args, device):
    from s3c.data.datasets import FoveatedUpletDataset
    from s3c.data.transforms import ShiftZoomUplet, FastShiftZoomUplet

    print(f"\n── Génération embeddings — {split} ({n_sac} vues/image) ──────────────────")
    complete = not args.no_complete

    dataset = FoveatedUpletDataset(
        base_folder=dataset_raw,
        zoom=zoom,
        std=std,
        n_uplet=n_sac,
        transform=transform,
        output_size=resolution,
        start_center=False,
        path=True,
        random_levels=False,   # image complète (défaut True = niveaux de dégradation aléatoires)
    )
    if split == "train" and args.train_per_class is not None:
        counts, kept = {}, []
        for path, label in dataset.base.samples:
            if counts.get(label, 0) < args.train_per_class:
                kept.append((path, label))
                counts[label] = counts.get(label, 0) + 1
        dataset.base.samples = kept
        print(f"  train réduit à {args.train_per_class} images par classe : {len(kept)} images")

    # pré-filtrage : retirer les images dont le .pt est déjà complet AVANT le DataLoader,
    # sinon les workers décodent quand même chaque JPEG et calculent ses vues.
    # Le nombre de vues se déduit de la taille du fichier (une seule lecture par taille distincte).
    if not args.overwrite:
        size_to_n = {}
        def n_views(p):
            s = p.stat().st_size
            if s not in size_to_n:
                try:
                    size_to_n[s] = torch.load(p, map_location="cpu")["zs"].shape[0]
                except Exception:
                    return 0            # fichier illisible : à régénérer (on ne met pas la taille en cache)
            return size_to_n[s]
        todo = []
        for path, label in tqdm(dataset.base.samples, desc=f"scan {split}"):
            out_path = (out_root / Path(path).relative_to(dataset.path_root)).with_suffix(".pt")
            if out_path.exists() and (not complete or n_views(out_path) >= n_sac):
                continue
            todo.append((path, label))
        print(f"  {len(dataset.base.samples) - len(todo)} déjà complets, {len(todo)} à générer/compléter "
              f"(vues par taille de fichier : {sorted(size_to_n.values())})")
        dataset.base.samples = todo
        if not todo:
            return

    # zoom calculé une fois par image au lieu d'une fois par vue (vues identiques)
    if type(dataset.shiftzoom_transform) is ShiftZoomUplet:
        dataset.shiftzoom_transform = FastShiftZoomUplet.from_ref(dataset.shiftzoom_transform)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2,
    )

    skipped, completed, created = 0, 0, 0
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for imgs, xs, ys, zooms, labels, rel_paths in tqdm(loader):

        # état de chaque image du batch : None = à créer, dict = .pt existant à compléter
        out_paths = [(out_root / rel_path).with_suffix(".pt") for rel_path in rel_paths]
        olds = []
        for out_path in out_paths:
            old = None
            if not args.overwrite and out_path.exists():
                if complete:
                    try:
                        old = torch.load(out_path, map_location="cpu")
                        if old["zs"].shape[0] >= n_sac:
                            old = "done"
                    except Exception:
                        old = None      # fichier illisible : régénéré entièrement
                else:
                    old = "done"
            olds.append(old)

        n_missing = [0 if old == "done" else n_sac if old is None else n_sac - old["zs"].shape[0]
                     for old in olds]
        skipped += sum(m == 0 for m in n_missing)
        n_need = max(n_missing)
        if n_need == 0:
            continue

        # on n'encode que les n_need premières vues (le coût est GPU)
        imgs = imgs[:, :n_need].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype), torch.inference_mode():
            z = encode(model, transform, imgs, embed_dim)    # (B, n_need, D)
        z = z.half().cpu()     # un seul transfert GPU -> CPU pour tout le batch

        for i, out_path in enumerate(out_paths):
            m = n_missing[i]
            if m == 0:
                continue
            new = {
                "zs": z[i, :m].clone(),     # clone : ne pas sérialiser tout le batch avec la vue
                "xs": xs[i, :m].cpu(),
                "ys": ys[i, :m].cpu(),
            }
            old = olds[i]
            if old is None:
                created += 1
                data_to_save = new
            else:
                completed += 1
                data_to_save = {k: torch.cat([old[k], new[k].to(old[k].dtype)]) for k in ("zs", "xs", "ys")}

            out_path.parent.mkdir(parents=True, exist_ok=True)
            # écriture atomique : une interruption ne laisse jamais un .pt tronqué
            tmp_path = out_path.with_suffix(".pt.tmp")
            torch.save(data_to_save, tmp_path)
            os.replace(tmp_path, out_path)

    print(f"  Terminé — {created} créés, {completed} complétés, {skipped} déjà complets.")


# ── lancement ───────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    m, d, t = cfg["model"], cfg["data"], cfg["training"]

    transform = m["transform"]
    if transform not in ("fovea", "flat"):
        raise ValueError(f"model.transform doit valoir 'fovea' ou 'flat', reçu : {transform!r}")
    zoom = float(t["zoom"])
    std = float(t["std_max"]) / zoom             # amplitude de fin d'entraînement (0.5 / 1.5 ≈ 0.33)
    resolution = m["mosaic_size"]
    embed_dim = m["emb_dim"]
    checkpoint_path = None if args.orig else Path(args.checkpoint) if args.checkpoint else find_checkpoint(t)
    if args.save_dir:
        save_dir = Path(args.save_dir)
    else:
        name = database_name(args.config, args.orig)
        if checkpoint_path is not None and not args.no_timestamp:   # --orig : pas de checkpoint, pas de date
            stem = checkpoint_path.stem                       # 2026_11_25_checkpoint
            name += "_" + (stem[:-len("_checkpoint")] if stem.endswith("_checkpoint") else stem)
        save_dir = Path("data") / name

    print(f"config     : {args.config}")
    print(f"transform  : {transform}   zoom={zoom}   std={std:.3f}   résolution={resolution}")
    print(f"poids      : {'DINO d origine (--orig)' if args.orig else checkpoint_path}")
    print(f"base       : {save_dir}   (overwrite={args.overwrite}, complete={not args.no_complete})")
    print(f"données    : {d['train_dir']} | {d['val_dir']}")
    if args.dry_run:
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible (pilote NVIDIA ? cf. nvidia-smi) : génération sur CPU beaucoup trop lente")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(m, transform, checkpoint_path, device)

    raw = {
        "train": datasets.ImageFolder(os.path.expanduser(d["train_dir"]), transform=None),
        "val":   datasets.ImageFolder(os.path.expanduser(d["val_dir"]), transform=None),
    }

    # contrôle : la version rapide des vues donne les mêmes vues que la version de référence
    from s3c.data.transforms import check_fast_shift_zoom
    val = raw["val"]
    check_fast_shift_zoom([val[k][0] for k in range(0, len(val), len(val) // 5)][:5],
                          zoom=zoom, std=std, n_uplet=args.n_uplet)

    for split in args.splits:
        n_sac = args.n_uplet if split == "val" or args.n_uplet_train is None else args.n_uplet_train
        generate_embeddings(model, transform, split, raw[split], save_dir / split, n_sac, zoom, std,
                            resolution, embed_dim, args, device)


if __name__ == "__main__":
    main()
