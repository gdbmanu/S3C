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
from s3c.data.transforms import ShiftZoomUplet, FoveatedPyramidTransform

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
train_per_class = None          # None = tout le train ; ex. 300 -> 300 images par classe (~4x plus rapide)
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

# ── accélération : zoom calculé une seule fois par image ─────────────────
# ShiftZoomUplet.shift_zoom ré-agrandit l'image entière (bicubique x1.5) pour CHACUNE des n_uplet vues,
# alors que le zoom est le même pour toutes : ~4x plus lent que nécessaire côté CPU.
# FastShiftZoomUplet fait le resize une fois puis découpe les vues : résultat identique pixel à pixel
# (même tirage aléatoire, même découpe, même padding reflect) -- vérifié par check_fast_shift_zoom().
from torchvision.transforms import functional as FF

class FastShiftZoomUplet(ShiftZoomUplet):
    def __call__(self, img, views_list=None):
        w, h = img.size
        size_ref = min(w, h)
        w_zoomed, h_zoomed = int(w * self.zoom), int(h * self.zoom)
        zoomed_ref = min(w_zoomed, h_zoomed)
        img_zoomed = FF.resize(img, (h_zoomed, w_zoomed), interpolation=Image.BICUBIC)   # une seule fois

        if views_list is None:
            coords = []
            for i in range(self.n_uplet):
                if self.start_center and i == 0:
                    sx, sy = [0, 0]
                else:
                    sx, sy = np.random.normal(0, self.std, 2)
                    sx, sy = float(np.clip(sx, -1, 1)), float(np.clip(sy, -1, 1))
                coords.append((sx, sy))
        else:
            coords = views_list

        views = []
        for sx, sy in coords:
            cx = w_zoomed / 2 + zoomed_ref * sx / 2
            cy = h_zoomed / 2 + zoomed_ref * sy / 2
            left, top = int(cx - size_ref / 2), int(cy - size_ref / 2)
            right, bottom = left + size_ref, top + size_ref
            pl, pt = max(0, -left), max(0, -top)
            pr, pb = max(0, right - w_zoomed), max(0, bottom - h_zoomed)
            src = img_zoomed
            if any([pl, pt, pr, pb]):
                src = FF.pad(img_zoomed, (pl, pt, pr, pb), padding_mode='reflect')
            left += pl
            top += pt
            views.append((src.crop((left, top, left + size_ref, top + size_ref)), sx, sy, self.zoom))
        return views


def check_fast_shift_zoom(dataset_raw, n_images=5, seed=0):
    """Vérifie que FastShiftZoomUplet produit exactement les mêmes vues que ShiftZoomUplet."""
    ref = ShiftZoomUplet(zoom=zoom, std=std, n_uplet=n_uplet, start_center=False)
    fast = FastShiftZoomUplet(zoom=zoom, std=std, n_uplet=n_uplet, start_center=False)
    for k in range(n_images):
        img, _ = dataset_raw[k * 997 % len(dataset_raw)]
        np.random.seed(seed + k); v_ref = ref(img)
        np.random.seed(seed + k); v_fast = fast(img)
        for (a, xa, ya, _), (b, xb, yb, _) in zip(v_ref, v_fast):
            if (xa, ya) != (xb, yb) or not np.array_equal(np.asarray(a), np.asarray(b)):
                raise RuntimeError("FastShiftZoomUplet diffère de ShiftZoomUplet : ne pas l'utiliser")
    print(f"✅ FastShiftZoomUplet identique à ShiftZoomUplet ({n_images} images x {n_uplet} vues)")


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
        dataset.shiftzoom_transform = FastShiftZoomUplet(zoom=zoom, std=std, n_uplet=n_sac,
                                                         start_center=False)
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

     
    loader  = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
        prefetch_factor = 2,    # 32 workers x 2 batches x ~330 Mo ≈ 21 Go de RAM
    )

    model.eval()
    out_root = Path(output_dir) / split
    skipped  = 0
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() \
                else torch.float16

    for batch_idx, (imgs, xs, ys, zooms, labels, rel_paths) in enumerate(tqdm(loader)):

        skip = False
        for i, rel_path in enumerate(rel_paths):
            out_path = out_root / rel_path
            out_path = out_path.with_suffix(".pt")    # remplace .JPEG par .pt

            # skip si déjà généré (reprise après interruption)
            if out_path.exists():
                skipped += 1
                print(f'{out_path} skip')
                skip = True
                continue
        if skip:
            continue

        # imgs : (B, n_sac, 3, H, W)
        imgs = imgs.to(device)

        with torch.cuda.amp.autocast(dtype=amp_dtype):
            with torch.inference_mode():
                z = model(imgs)    # (B, n_sac, D)

        z = z.half().cpu()     # un seul transfert GPU -> CPU pour tout le batch

        # sauvegarder chaque embedding dans un dossier séparé
        for i, rel_path in enumerate(rel_paths):
            out_path = out_root / rel_path
            out_path = out_path.with_suffix(".pt")    # remplace .JPEG par .pt

            # skip si déjà généré (reprise après interruption)
            '''if out_path.exists():
                skipped += 1
                print(f'{out_path} skip')
                continue'''

            out_path.parent.mkdir(parents=True, exist_ok=True)
            # Sauvegarder z[i], xs[i], et ys[i] dans un dictionnaire
            data_to_save = {
                "zs": z[i].clone(),     # clone : ne pas sérialiser tout le batch avec la vue
                "xs": xs[i].cpu(),  # 
                "ys": ys[i].cpu(),  # 
            }

            torch.save(data_to_save, out_path)

    print(f"  Terminé — {skipped} fichiers déjà existants ignorés.")



 # ── lancement ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    check_fast_shift_zoom(val_dataset_raw)

    # val d'abord (petit, sert aux deux tests), puis train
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


