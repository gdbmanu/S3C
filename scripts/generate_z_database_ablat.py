# %%
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import random
import copy

import subprocess

from urllib.request import urlopen

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from torchvision import datasets, transforms

from pathlib import Path


from s3c.models.foveated_vit import FoveatedMultiViT, build_foveated_pos_embed
from s3c.models.heads import FovealSetTransformer
from s3c.data.datasets import FoveatedUpletDataset, FoveatedGridDataset, make_dataloader
from s3c.data.transforms import ShiftZoomUplet, FoveatedPyramidTransform, FastShiftZoomUplet, check_fast_shift_zoom

import timm

from PIL import Image

from tqdm import tqdm


# --- Configuration générale ---
# data_dir = val_dir = "/home/INT/dauce.e/data/Imagenet_full/val"   # Imagenet Validation set
batch_size = 56
num_workers = 32                # BRAIN-LID-008 : 24 cœurs / 48 threads ; le goulot est CPU (décodage JPEG + vues)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA indisponible (pilote NVIDIA ? cf. nvidia-smi) : génération sur CPU beaucoup trop lente")
device = torch.device("cuda")

resolution = 128
embed_dim = 768

n_uplet = 30                    # vues par image (la tête linéaire n'en tire qu'une par image et par epoch)
overwrite = False               # True : réécrit les .pt existants (pas besoin de rm -r) ;
                                # False : les saute (reprise après interruption)
complete = True                 # True (avec overwrite=False) : un .pt existant qui a moins de n_sac vues est
                                # complété par de nouvelles vues tirées au hasard, ajoutées après les anciennes
train_per_class = None          # None = tout le train ; ex. 300 -> 300 images par classe (~4x plus rapide)
n_uplet_train = None            # vues par image pour le train (None = n_uplet). Le coût est GPU (~46 GFLOP/vue) :
                                # 10 vues -> ~3x plus rapide ; la tête linéaire tire 1 vue/image/epoch (20 epochs)
grid = False
orig = False
n_grid = 11


# Monter le dossier distant
local=True
if local == False:
    mount_point = os.path.expanduser("~/imagenet_mount")

    try:
        os.makedirs(mount_point, exist_ok=True)
        subprocess.run(["sshfs", "dauce.e@brain-lid-004:data/Imagenet_full", mount_point, "-o", "reconnect"], check=True)
    except:
        pass

    train_dir = os.path.join(mount_point, "train")
    val_dir = os.path.join(mount_point, "val")
else:
    train_dir = "~/data/Imagenet_full/train"   # Imagenet Validation set
    val_dir = "~/data/Imagenet_full/val"   # Imagenet Validation set

load_dir = "../checkpoints/checkpoints_teacher_student_ablat"

save_dir = "data/Imagenet_Z_ablat_full"   # images complètes (random_levels=False) ; ne pas écraser Imagenet_Z_ablat

epoch_teacher = 20

zoom = 1.5

std = 0.5 / zoom

model_name = "vit_base_patch8_224.dino"
model_orig = timm.create_model(model_name, pretrained=True)

#model.head = nn.Identity()  # Supprimer la tête existante
model_orig.patch_embed.strict_img_size = False
norm_ref = copy.deepcopy(model_orig.norm)

#state_dict = torch.load("dino_v3_tiny_pretrained.pth")
#model.load_state_dict(state_dict, strict=False)

build_foveated_pos_embed(model_orig,
                        base_img_size=224,
                        patch_size=8,
                        mosaic_sub_patch_grid=8,   # 8 patches par sous-image (64px/8)
                        scales=(1.0, 0.5, 0.25, 0.125))

model = FoveatedMultiViT(model_orig, norm=False)

if not orig:
    checkpoint_path = os.path.join(load_dir, f"20261105_checkpoint.pt")  # exemple
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Vérifie les clés disponibles
    print("Clés du checkpoint :", checkpoint.keys())
    # --- Récupération des poids du teacher ---
    if "teacher" not in checkpoint:
        raise KeyError(f"Aucune clé 'teacher' trouvée dans {checkpoint_path}")

    state_dict = checkpoint["teacher"]


    # --- Chargement dans le modèle ---
    missing, unexpected = model.model.load_state_dict(state_dict, strict=False)

    print("➡️ Poids chargés (teacher).")
    print("❗ Paramètres manquants :", missing)
    print("⚠️ Paramètres inattendus :", unexpected)


model.model.norm = nn.Identity() # pas de normalisation en sortie !
model.to(device)

# 2. Geler le backbone
for param in model.parameters():
    param.requires_grad = False

train_dataset_raw   = datasets.ImageFolder(train_dir, transform=None)
val_dataset_raw   = datasets.ImageFolder(val_dir, transform=None)

# ── fonction principale ───────────────────────────────────────────────────
@torch.no_grad()
def generate_embeddings(model, split, dataset_raw, output_dir,
                        n_sac, zoom, std,
                        batch_size, num_workers, device):
    """
    Génère et sauvegarde les embeddings pour un split (train ou val).
    """
    print(f"\n── Génération embeddings — {split} ──────────────────────────")
    
    if not grid:
        dataset = FoveatedUpletDataset(
            base_folder=dataset_raw, # ImageFolder
            zoom=zoom,
            std=std,
            start_center=False, 
            n_uplet=n_sac,
            path=True,
            random_levels=False,   # image complète (défaut True = niveaux de dégradation aléatoires)
        )
        if split == "train" and train_per_class is not None:
            counts, kept = {}, []
            for path, label in dataset.base.samples:
                if counts.get(label, 0) < train_per_class:
                    kept.append((path, label))
                    counts[label] = counts.get(label, 0) + 1
            dataset.base.samples = kept
            print(f"  train réduit à {train_per_class} images par classe : {len(kept)} images")
    else:
        dataset = FoveatedGridDataset(
            base_folder=dataset_raw, # ImageFolder
            zoom=zoom,
            n_grid=n_grid,
            path=True,
            random_levels=False,   # image complète (défaut True = niveaux de dégradation aléatoires)
        )

    out_root = Path(output_dir) / split

    # pré-filtrage : retirer les images dont le .pt est déjà complet AVANT le DataLoader,
    # sinon les workers décodent quand même chaque JPEG et calculent ses vues (~3 s/batch pour rien).
    # Le nombre de vues se déduit de la taille du fichier (une seule lecture par taille distincte).
    if not overwrite and not grid:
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

    from torch.utils.data import Subset

    '''# Calculer la taille des 10% finaux
    dataset_size = len(dataset)
    last_7_percent_size = int(0.07 * dataset_size)
    start_idx = dataset_size - last_7_percent_size

    # Créer un sous-ensemble avec les derniers 10%
    subset_indices = range(start_idx, dataset_size)
    last_7_percent_dataset = Subset(dataset, subset_indices)

    # Créer le DataLoader sur ce sous-ensemble
    loader = DataLoader(
        last_7_percent_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )'''

     
    # zoom calculé une fois par image au lieu d'une fois par vue (~4x plus rapide, vues identiques)
    if type(dataset.shiftzoom_transform) is ShiftZoomUplet:
        dataset.shiftzoom_transform = FastShiftZoomUplet.from_ref(dataset.shiftzoom_transform)

    loader  = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
        prefetch_factor = 2,    # 32 workers x 2 batches x ~330 Mo ≈ 21 Go de RAM
    )

    model.eval()
    skipped, completed, created = 0, 0, 0
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() \
                else torch.float16

    for batch_idx, (imgs, xs, ys, zooms, labels, rel_paths) in enumerate(tqdm(loader)):

        # état de chaque image du batch : None = à créer, dict = .pt existant à compléter
        out_paths = [(out_root / rel_path).with_suffix(".pt") for rel_path in rel_paths]
        olds = []
        for out_path in out_paths:
            old = None
            if not overwrite and out_path.exists():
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

        # imgs : (B, n_sac, 3, H, W) ; on n'encode que les n_need premières vues (le coût est GPU)
        imgs = imgs[:, :n_need].to(device)

        with torch.cuda.amp.autocast(dtype=amp_dtype):
            with torch.inference_mode():
                z = model(imgs)    # (B, n_need, D)

        z = z.half().cpu()     # un seul transfert GPU -> CPU pour tout le batch

        # sauvegarder chaque embedding dans un dossier séparé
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



 # ── lancement ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # val d'abord (petit, sert aux deux tests), puis train
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    check_fast_shift_zoom([val_dataset_raw[k][0] for k in range(0, len(val_dataset_raw), len(val_dataset_raw) // 5)][:5],
                          zoom=zoom, std=std, n_uplet=n_uplet)

    # val d'abord (petit, sert aux tests), puis train
    for split, dataset_raw in [("val",   val_dataset_raw),
                               ("train", train_dataset_raw),
                               ]:
        generate_embeddings(
            model           = model,       # FoveatedMultiViT déjà chargé
            split           = split,
            dataset_raw     = dataset_raw,
            output_dir      = save_dir,
            n_sac           = n_uplet if split == "val" or n_uplet_train is None else n_uplet_train,
            zoom            = zoom,
            std             = std,
            batch_size      = batch_size,
            num_workers     = num_workers,
            device          = device,
        )


