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


from s3c.models.foveated_vit import FoveatedMultiViT, build_flat_pos_embed
from s3c.models.heads import FovealSetTransformer
from s3c.data.datasets import FoveatedUpletDataset, make_dataloader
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

n_uplet = 30
overwrite = False               # True : réécrit les .pt existants (pas besoin de rm -r) ;
                                # False : les saute (reprise après interruption)

orig = False


# Monter le dossier distant
local=True
if local == False:
    mount_point = os.path.expanduser("~/imagenet_mount")

    if not os.path.ismount(mount_point):
        subprocess.run(["sshfs", "dauce.e@brain-lid-004:data/Imagenet_full", mount_point, "-o", "reconnect"], check=True)

    # Ton code ici, en utilisant mount_point
    train_dir = os.path.join(mount_point, "train")
    val_dir = os.path.join(mount_point, "val")
else:
    train_dir = "~/data/Imagenet_full/train"   # Imagenet Validation set
    val_dir = "~/data/Imagenet_full/val"   # Imagenet Validation set

#load_dir = "../checkpoints/checkpoints_EMA_Xattn_260416"

load_dir = "../checkpoints/checkpoints_teacher_student_flat"

transform = "flat"

save_dir = "data/Imagenet_Z_flat"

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

build_flat_pos_embed(model_orig,
                    base_img_size=224,
                    patch_size=8,
                    dest_image_size = resolution,
)

model = model_orig # FoveatedMultiViT(model_orig, norm=False)

if not orig:
    checkpoint_path = os.path.join(load_dir, f"20261022_checkpoint.pt")  # exemple
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Vérifie les clés disponibles
    print("Clés du checkpoint :", checkpoint.keys())
    # --- Récupération des poids du teacher ---
    if "teacher" not in checkpoint:
        raise KeyError(f"Aucune clé 'teacher' trouvée dans {checkpoint_path}")

    state_dict = checkpoint["teacher"]

    # --- Chargement dans le modèle ---
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    print("➡️ Poids chargés (teacher).")
    print("❗ Paramètres manquants :", missing)
    print("⚠️ Paramètres inattendus :", unexpected)


model.norm = nn.Identity() # pas de normalisation en sortie !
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
    
    dataset = FoveatedUpletDataset(
        base_folder=dataset_raw, # ImageFolder
        zoom=zoom,
        std=std,
        n_uplet=n_sac,
        transform=transform,
        start_center=False, 
        path=True,
        random_levels=False,   # image complète (défaut True = niveaux de dégradation aléatoires)
    )
     
    # zoom calculé une fois par image au lieu d'une fois par vue (~4x plus rapide, vues identiques)
    if type(dataset.shiftzoom_transform) is ShiftZoomUplet:
        dataset.shiftzoom_transform = FastShiftZoomUplet.from_ref(dataset.shiftzoom_transform)

    loader  = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory=True,           # utile seulement si vous entrainez sur GPU
        persistent_workers=True,   # evite de relancer les workers a chaque epoque
        prefetch_factor=4,         # nb de batches prechargés d'avance par worker
        drop_last=True,
    )

    model.eval()
    out_root = Path(output_dir) / split
    skipped  = 0
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() \
                else torch.float16

    for batch_idx, (imgs, xs, ys, zooms, labels, rel_paths) in enumerate(tqdm(loader)):
        # imgs : (B, n_sac, 3, H, W)
        imgs = imgs.to(device)
        B = imgs.shape[0]                  # le dernier batch peut être incomplet
        imgs = imgs.view(B * n_uplet, 3, resolution, resolution)

        with torch.cuda.amp.autocast(dtype=amp_dtype):
            with torch.inference_mode():
                z = model.forward_features(imgs)[:,0,:]    # (B* n_sac, D)
        z = z.view(B, n_uplet, embed_dim)

        z = z.half().cpu()     # un seul transfert GPU -> CPU pour tout le batch

        # sauvegarder chaque embedding dans un dossier séparé
        for i, rel_path in enumerate(rel_paths):
            out_path = out_root / rel_path
            out_path = out_path.with_suffix(".pt")    # remplace .JPEG par .pt

            # skip si déjà généré (reprise après interruption)
            if not overwrite and out_path.exists():
                skipped += 1
                continue

            out_path.parent.mkdir(parents=True, exist_ok=True)
            # Sauvegarder z[i], xs[i], et ys[i] dans un dictionnaire
            data_to_save = {
                "zs": z[i].clone(),     # clone : ne sérialiser que cette image
                "xs": xs[i].cpu(),  # 
                "ys": ys[i].cpu(),  # 
            }

            torch.save(data_to_save, out_path)

    print(f"  Terminé — {skipped} fichiers déjà existants ignorés.")

# from concurrent.futures import ThreadPoolExecutor

# @torch.no_grad()
# def generate_embeddings(model, split, dataset_raw, output_dir,
#                          n_sac, zoom, std,
#                          batch_size, num_workers, device):
#     print(f"\n── Génération embeddings — {split} ──────────────────────────")

#     out_root = Path(output_dir) / split

#     # filtre les images deja traitees AVANT de construire le dataset :
#     # on ne paie ni le cout CPU (ShiftZoomUplet) ni le GPU pour elles.
#     root = Path(dataset_raw.root)
#     todo_samples, n_already = [], 0
#     for path, label in dataset_raw.samples:
#         rel_path = Path(path).relative_to(root)
#         out_path = (out_root / rel_path).with_suffix(".pt")
#         (todo_samples if not out_path.exists() else [None]).append((path, label)) \
#             if not out_path.exists() else None
#         if out_path.exists():
#             n_already += 1
#         else:
#             todo_samples.append((path, label))
#     dataset_raw.samples = todo_samples
#     dataset_raw.imgs = todo_samples

#     if not todo_samples:
#         print(f"  Rien a faire — {n_already} fichiers deja generes.")
#         return

#     dataset = FlatUpletDataset(
#         base_folder=dataset_raw, zoom=zoom, std=std,
#         start_center=False, n_uplet=n_sac, path=True,
#     )
#     loader = DataLoader(
#         dataset, batch_size=batch_size, shuffle=False,
#         num_workers=num_workers, pin_memory=True,
#         persistent_workers=True, prefetch_factor=4, drop_last=True,
#     )

#     model.eval()
#     amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

#     seen_dirs = set()
#     futures = []

#     def save_one(out_path, zs, xs_i, ys_i):
#         parent = out_path.parent
#         if parent not in seen_dirs:
#             parent.mkdir(parents=True, exist_ok=True)
#             seen_dirs.add(parent)
#         torch.save({"zs": zs, "xs": xs_i, "ys": ys_i}, out_path)

#     with ThreadPoolExecutor(max_workers=4) as io_pool, torch.inference_mode():
#         for imgs, xs, ys, zooms, labels, rel_paths in tqdm(loader):
#             B, V, C, H, W = imgs.shape
#             imgs = imgs.to(device, non_blocking=True).view(B * V, C, H, W)

#             with torch.autocast(device_type=device.type, dtype=amp_dtype):
#                 z = model(imgs)                # (B*V, D)
#             D = z.shape[-1]
#             z_cpu = z.view(B, V, D).half().cpu()   # un seul transfert GPU->CPU pour tout le batch

#             for i, rel_path in enumerate(rel_paths):
#                 out_path = (out_root / rel_path).with_suffix(".pt")
#                 futures.append(io_pool.submit(save_one, out_path, z_cpu[i], xs[i], ys[i]))

#         for f in futures:
#             f.result()  # propage toute erreur d'ecriture (disque plein, permissions...)

#     print(f"  Terminé — {n_already} fichiers déjà existants ignorés.")



 # ── lancement ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # charger modèle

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
            n_sac           = n_uplet,
            zoom            = zoom,
            std             = std,
            batch_size      = batch_size,
            num_workers     = num_workers,
            device          = device,
        )


