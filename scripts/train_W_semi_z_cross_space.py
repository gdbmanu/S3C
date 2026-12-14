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
import torch.nn.functional as F

from torch.utils.data import DataLoader

from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

from torchvision import datasets
from torchvision.datasets import ImageNet
from torchvision.datasets import ImageFolder

import clip

from torchvision.models import ResNet50_Weights


from s3c.models.heads import WhatTransformer, AttentionPooling, ShiftPredictor, ShiftPredictor2 #FovealSetTransformer
from s3c.data.datasets import ImageNetZDataset
from s3c.models.heads import  PosPredictor
from s3c.utils.training import get_parent_synset

import timm

from PIL import Image

from tqdm import tqdm

from datetime import datetime


# --- Configuration générale ---
# data_dir = val_dir = "/home/INT/dauce.e/data/Imagenet_full/val"   # Imagenet Validation set
batch_size = 256 #128 #
num_workers = 12
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

embed_dim = 768
bottleneck_dim = 768

epoch_teacher = 20

zoom = 1.5
std = 0.5 / zoom 

n_sab = 2 #

n_heads = 12

n_saccades_max = 30 
n_uplet_teacher = 15
n_probes = 3

grid = False
orig = False
flat = False

curriculum = False
finetune = False

if grid:
    n_saccades_max = 121
    n_uplet_teacher = 40

train_epochs = 100
lam = 0.05           # λ : trade-off JEPA / SIGReg
mu = 1               # spatial probe weight

pos_supervised = True # !!
alpha = 1e-5
delta = 3e-6

inv_temp = 1
stop_gradient = False

use_synset_embeddings = True # 
index_embeddings = True # False # True
synset_level = 4
if use_synset_embeddings:
    label_smoothing = 0.5
else:
    label_smoothing = 0.8
label_mask = 0.2

residual = True
skip_ff_l = True

suffix = ""
suffix = suffix + f"_a{alpha}"
suffix = suffix + f"_d{delta}"
suffix = suffix + f'_mask{label_mask}'

if pos_supervised:
    suffix = suffix + "_POS_SUP"

if curriculum or finetune:
    #load_dir = "../checkpoints/260630_ISTQ_3_semi_z_lam0.05_mu_1_sab2_LeJ_SUP_a3e-06_TEST_CROSS_RES_DETACH_SMOOTH_APOS2_s3_t5_space"
    assert False # TODO
if curriculum: suffix = suffix + "_CURRI"
if finetune: 
    suffix = suffix + "_FINE"
    
if stop_gradient : suffix = suffix + "_STOP"
if inv_temp != 1: suffix = suffix + f"_IT{inv_temp}"
if bottleneck_dim != 768 : suffix = suffix + f"_BOTTLE{bottleneck_dim}"

if label_smoothing != 0.:
    suffix = suffix + f"_SMOOTH{label_smoothing}"
if index_embeddings:
    suffix = suffix + "_INDEX"
if use_synset_embeddings:
    suffix = suffix + f"_SYNSET{synset_level}"
if residual:
    suffix = suffix + f"_RESID"
if skip_ff_l:
    suffix = suffix + "_SKIP"

if grid : suffix = suffix + "_GRID"
if orig: suffix = suffix + "_ORIG"
if flat: suffix = suffix + "_FLAT"

save_dir = f"../checkpoints/{datetime.now().strftime('%y%m%d')}_W_sab{n_sab}_{suffix}_t{n_uplet_teacher}_space"

# Monter le dossier distant
local=True
if local == False:
    if grid: 
        mount_point = os.path.expanduser("~/imagenet_grid")
        try:
            os.makedirs(mount_point, exist_ok=True)
            subprocess.run(["sshfs", "dauce.e@brain-lid-008:Recherche/scripts/S3C/scripts/data/Imagenet_grid_Z", mount_point, "-o", "reconnect"], check=True)
        except:
            pass
    elif orig: 
        if flat:
            mount_point = os.path.expanduser("~/imagenet_orig_flat")
            try:
                os.makedirs(mount_point, exist_ok=True)
                subprocess.run(["sshfs", "dauce.e@brain-lid-008:Recherche/scripts/S3C/scripts/data/Imagenet_Z_orig_flat", mount_point, "-o", "reconnect"], check=True)
            except:
                pass
        else:
            mount_point = os.path.expanduser("~/imagenet_orig")
            try:
                os.makedirs(mount_point, exist_ok=True)
                subprocess.run(["sshfs", "dauce.e@brain-lid-008:Recherche/scripts/S3C/scripts/data/Imagenet_Z_orig", mount_point, "-o", "reconnect"], check=True)
            except:
                pass
    else:
        mount_point = os.path.expanduser("~/imagenet")
        try:
            os.makedirs(mount_point, exist_ok=True)
            #subprocess.run(["sshfs", "dauce.e@brain-lid-004:Recherche/scripts/S3C/scripts/data/Imagenet_Z", mount_point, "-o", "reconnect"], check=True)
            subprocess.run(["sshfs", "dauce.e@brain-lid-004:Recherche/scripts/S3C/scripts/data/Imagenet_Z_20261125", mount_point, "-o", "reconnect"], check=True)
        except:
            pass
    train_dir = os.path.join(mount_point, "train")
    val_dir = os.path.join(mount_point, "val")
else:
    if grid:
        train_dir = "data/Imagenet_grid_Z/train"   # Imagenet Validation set
        val_dir = "data/Imagenet_grid_Z/val"   # Imagenet Validation set
    elif orig:
        if flat:
            train_dir = "data/Imagenet_Z_orig_flat/train"   # Imagenet Validation set
            val_dir = "data/Imagenet_Z_orig_flat/val"   # Imagenet Validation set
        else:
            train_dir = "data/Imagenet_Z_orig/train"   # Imagenet Validation set
            val_dir = "data/Imagenet_Z_orig/val"   # Imagenet Validation set
    else:
        if flat:
            train_dir = "data/Imagenet_Z_flat/train"   # Imagenet Validation set
            val_dir = "data/Imagenet_Z_flat/val"   # Imagenet Validation set
        else:
            train_dir = "data/Imagenet_Z_20261125/train"   # Imagenet Validation set
            val_dir = "data/Imagenet_Z_20261125/val"   # Imagenet Validation set
            #train_dir = "data/Imagenet_Z/train"   # Imagenet Validation set
            #val_dir = "data/Imagenet_Z/val"   # Imagenet Validation set

train_dataset = ImageNetZDataset(train_dir) 
val_dataset   = ImageNetZDataset(val_dir) 

train_loader = DataLoader(
        train_dataset,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = num_workers,
    )
val_loader = DataLoader(
        val_dataset,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = num_workers,
    )

if use_synset_embeddings:

    dataset = ImageFolder(root='~/data/Imagenet_full/val')
    wnids = list(dataset.class_to_idx.keys())   # ['n01440764', ...]
    wnids = sorted(wnids)                        # ordre alphabétique = ordre ImageNet standard
    print(len(wnids))   # 1000

    label_to_parent = {}
    parent_names    = {}

    for idx, wnid in enumerate(wnids):
        parent = get_parent_synset(wnid, level=synset_level)
        parent_name = parent.lemmas()[0].name().replace('_', ' ')
        label_to_parent[idx] = parent_name
        parent_names[parent_name] = parent_names.get(parent_name, len(parent_names))

    # Mapping label_idx → indice du synset parent
    n_synsets = len(parent_names)
    label_to_synset_idx = {
        idx: parent_names[name]
        for idx, name in label_to_parent.items()
    }

    print(f"1000 classes → {n_synsets} synsets de niveau {synset_level}")
    # Tensor de mapping pour usage GPU
    label_to_synset_tensor = torch.tensor(
        [label_to_synset_idx[i] for i in range(1000)],
        dtype=torch.long
    ).to(device)   # (1000,)

    # Noms des synsets ordonnés par indice
    synset_names = sorted(parent_names.keys(), key=lambda x: parent_names[x])
    print(synset_names[:100])

    model, _ = clip.load("ViT-L/14")
    model.eval().cuda()

    texts = clip.tokenize([f"a photo of a {s}" for s in synset_names]).cuda()

    with torch.no_grad():
        synset_clip_embeddings = model.encode_text(texts)   # (n_synsets, 768)

    del model
    torch.cuda.empty_cache()
    if index_embeddings:
        emb = None
    else:
        emb = synset_clip_embeddings

    torch.save({
        'embeddings':      synset_clip_embeddings.cpu(),   # (n_synsets, 768)
        'synset_names':    synset_names,               # liste de noms
        'label_to_synset': label_to_synset_tensor.cpu(), # (1000,)
        'n_synsets':       n_synsets,
    }, f'imagenet_synset_{synset_level}_embeddings.pt')

    
    ist_transformer = WhatTransformer(n_heads=n_heads, n_blocks=n_sab, pretrained_embeddings=emb,
                                                    n_classes=n_synsets, residual=residual, skip_ff_l=skip_ff_l,
                                                    label_smoothing=label_smoothing, label_mask=label_mask)


else:
    classes = ResNet50_Weights.DEFAULT.meta['categories']
    print(len(classes))      # 1000
    print(classes[0])        # 'tench'
    print(classes[999])      # 'toilet tissue'
    # Pour CLIP
    texts = clip.tokenize([f"a photo of a {c}" for c in classes]).cuda()
    model, _ = clip.load("ViT-L/14")
    model.eval().cuda()
    with torch.no_grad():
        label_embeddings = model.encode_text(texts)        # (1000, 768)
    # Effacer le modèle CLIP après utilisation
    del model
    torch.cuda.empty_cache()
    if index_embeddings:
        emb = None
    else:
        emb = label_embeddings
    
    ist_transformer = WhatTransformer(n_heads=n_heads, n_blocks=n_sab, pretrained_embeddings=emb, residual=residual, skip_ff_l=skip_ff_l,
                                                    label_smoothing=label_smoothing, label_mask=label_mask)

# LINEAR PROBE

linear_head = nn.Sequential(
                nn.LayerNorm(embed_dim),                  
                nn.Linear(embed_dim, 1000),
            )


if curriculum or finetune:
    epoch_ist = 30
    checkpoint_path = os.path.join(load_dir, f"checkpoint_epoch{epoch_ist}.pt")  # exemple
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Vérifie les clés disponibles
    print("Clés du checkpoint :", checkpoint.keys())

    if "ist_transformer" not in checkpoint:
        raise KeyError(f"Aucune clé 'ist_transformer' trouvée dans {checkpoint_path}")
    state_dict = checkpoint["ist_transformer"]
    missing, unexpected = ist_transformer.load_state_dict(state_dict, strict=False)
    print("➡️ Poids chargés (ist_transformer).")
    print("❗ Paramètres manquants :", missing)
    print("⚠️ Paramètres inattendus :", unexpected)

    if "linear_head" not in checkpoint:
        raise KeyError(f"Aucune clé 'linear_head' trouvée dans {checkpoint_path}")
    state_dict = checkpoint["linear_head"]
    missing, unexpected = linear_head.load_state_dict(state_dict, strict=False)
    print("➡️ Poids chargés (linear_head).")
    print("❗ Paramètres manquants :", missing)
    print("⚠️ Paramètres inattendus :", unexpected)


if pos_supervised:
    if orig:
        if flat:
            z_linear_head = nn.Linear(embed_dim, 1000)
            z_linear_head_dir = "../checkpoints/checkpoints_260929_EMA_Xattn_linear_head_flat"
            checkpoint_path = os.path.join(z_linear_head_dir, f"checkpoint_epoch20.pt")  
        else:
            z_linear_head = nn.Linear(embed_dim, 1000)
            z_linear_head_dir = "../checkpoints/checkpoints_260414_EMA_Xattn_1_view"
            checkpoint_path = os.path.join(z_linear_head_dir, f"checkpoint_epoch20.pt")  
    else:
        z_linear_head = nn.Sequential(
                    nn.LayerNorm(embed_dim),                  
                    nn.Linear(embed_dim, 1000),
                )
        if flat:
            z_linear_head_dir = "../checkpoints/checkpoints_teacher_student_flat"
            checkpoint_path = os.path.join(z_linear_head_dir, f"20261022_linear_head_20261026_checkpoint.pt")  
        else:
            #z_linear_head = nn.Linear(embed_dim, 1000)
            #z_linear_head_dir = "../checkpoints/checkpoints_260414_EMA_Xattn_1_view"
            z_linear_head_dir = "../checkpoints/checkpoints_teacher_student"
            #checkpoint_path = os.path.join(z_linear_head_dir, f"checkpoint_epoch20.pt")  
            #checkpoint_path = os.path.join(z_linear_head_dir, f"20261016_linear_head_20261021_checkpoint.pt")  
            checkpoint_path = os.path.join(z_linear_head_dir, f"20261125_linear_head_20261021_checkpoint.pt")  
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Vérifie les clés disponibles
    print("Clés du checkpoint :", checkpoint.keys())
    # --- Récupération des poids du teacher ---
    if "classifier" not in checkpoint:
        raise KeyError(f"Aucune clé 'classifier' trouvée dans {checkpoint_path}")

    state_dict = checkpoint["classifier"]

    # --- Chargement dans le modèle ---
    missing, unexpected = z_linear_head.load_state_dict(state_dict, strict=False)

    print("➡️ Poids chargés (z_linear_head).")
    print("❗ Paramètres manquants :", missing)
    print("⚠️ Paramètres inattendus :", unexpected)

    z_linear_head.to(device)
    z_linear_head.train()

    # shift predictor
    
    
    
    if orig:
        if flat:
            pass
        else:
            pass 
    else:
        if flat:
            mlp_shift = ShiftPredictor2(emb_dim=embed_dim, hidden_dim=512)
            mlp_dir = "../checkpoints/checkpoints_teacher_student_flat"
            checkpoint_path = os.path.join(mlp_dir, f"20261022_shift_predictor_20261109_checkpoint.pt")  
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            state_dict = checkpoint["shift_predictor"]
        else:
            mlp_shift = ShiftPredictor2(emb_dim=embed_dim, hidden_dim=512)
            #epoch = 20
            #mlp_dir = "../checkpoints/checkpoints_EMA_Xattn_260416"
            mlp_dir = "../checkpoints/checkpoints_teacher_student"
            #checkpoint_path = os.path.join(mlp_dir, f"checkpoint_epoch{epoch}.pt")  # exemple
            checkpoint_path = os.path.join(mlp_dir, "20261016_shift_predictor_20261030_checkpoint.pt")  
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            state_dict = checkpoint["shift_predictor"]
    
    # --- Chargement dans le modèle ---
    if True:
        missing, unexpected = mlp_shift.load_state_dict(state_dict, strict=False)

        print("➡️ Poids chargés (mlp).")
        print("❗ Paramètres manquants :", missing)
        print("⚠️ Paramètres inattendus :", unexpected)

    mlp_shift.to(device)
    mlp_shift.eval()

ist_transformer.to(device)
ist_transformer.train()

# LINEAR PROBE

linear_head.to(device)
linear_head.train()   

os.makedirs(save_dir, exist_ok=True)

if finetune:
    linear_optimizer = torch.optim.AdamW([
        {'params': linear_head.parameters(), 'lr': alpha}], #1e-4}],
        weight_decay=3e-4, #0.04,  
    )            
    ist_transformer.requires_grad_(False)
else:
    if train_epochs >= 100:
        weight_decay=3e-4
    else:
        weight_decay=1e-3,
    optimizer = torch.optim.AdamW(
        [{'params': ist_transformer.parameters(), 'lr': delta}], #1e-5},
        weight_decay=weight_decay, #0.04,  
    )
    linear_optimizer = torch.optim.AdamW(
        [{'params': linear_head.parameters(), 'lr': alpha}], #1e-4}],
        weight_decay=weight_decay, #0.04,  
    )

#scaler = torch.cuda.amp.GradScaler()
if label_smoothing:
    criterion = nn.CrossEntropyLoss(label_smoothing = label_smoothing)
else:
    criterion = nn.CrossEntropyLoss()
mse = nn.MSELoss()

schedule = True
if train_epochs > 30:
    n_warm = train_epochs // 6
else:
    n_warm = 5
if schedule:
    warmup = LinearLR(linear_optimizer, start_factor=0.1, end_factor=1.0, total_iters=n_warm)
    cosine = CosineAnnealingLR(linear_optimizer, T_max=train_epochs - n_warm)
    scheduler = SequentialLR(linear_optimizer, schedulers=[warmup, cosine], milestones=[n_warm])
    

log_interval = 100

history = {"epoch": [], "batch": [], "loss": [],
        "loss_label": [], "loss_z_pos": [], "loss_z_pos_sup": [],
        "loss_shift": [], "loss_shift_sup": [], "loss_shift_ref": [], 
        "cosine_sim": [], "cosine_sim_sup": [], 
        "classif": [], "static classif": [], "sup classif": [], "static sup classif": []}

os.makedirs(save_dir, exist_ok=True)

global_step = 0

for epoch in range(train_epochs):  

    total_loss = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{train_epochs}")

    for batch_idx, (features, sxs, sys_, labels) in enumerate(pbar):

        batch_size, n = sxs.shape

        #features  : (B, n_saccades_max, 768)
        features = features.to(device)
        labels   = labels.to(device)
        sxs   = sxs.to(device)
        sys_   = sys_.to(device)

        if pos_supervised:
            logits = z_linear_head(features.view(batch_size * n_saccades_max, -1))   # (B*n_sac, 1000)
            logits = logits.view(batch_size, n_saccades_max, 1000)                    # (B, n_sac, 1000)

            # log-vraisemblance du label correct pour chaque saccade (log-softmax, pas le logit brut :
            # le logit n'est pas normalisé sur les classes et ne classe pas les vues de la même façon)
            correct_logits = logits.log_softmax(dim=-1)[torch.arange(batch_size), :, labels]   # (B, n_sac)
            # meilleure saccade
            i_star = correct_logits.argmax(dim=1)                            # (B,)
            # coordonnées
            x_star = sxs[torch.arange(batch_size),  i_star]                          # (B,)
            y_star = sys_[torch.arange(batch_size), i_star]  
            star_target = torch.stack([x_star, y_star], dim=1)    
            z_star = features[torch.arange(batch_size), i_star, :]                          # (B,)

        # Génère des indices aléatoires pour chaque échantillon du batch
        # Shape : (batch_size, k)
        perms = torch.stack([torch.randperm(n_saccades_max) for _ in range(batch_size)])

        b_teacher = np.random.randint(1, n_uplet_teacher) # !!
        idx_t = perms[:, :b_teacher]
        

        features_t = features[torch.arange(batch_size).unsqueeze(1), idx_t, :].to(device)  # (batch_size, k, 768)

        


        if use_synset_embeddings:
            mem_labels = labels
            labels = label_to_synset_tensor[labels]   # (B,) — conversion immédiate

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            output_t = ist_transformer(features_t[:, :n_uplet_teacher,:], labels) 

            loss = F.mse_loss(output_t[:,0,:], z_star)
           
            if use_synset_embeddings:
                labels = mem_labels
           
            ### LABEL LOSS           
            output_t_head = linear_head(output_t[:,0,:].detach().clone()) 
            loss_label = criterion(output_t_head, labels)

            

        if not finetune:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ist_transformer.parameters(), 1.0)
            optimizer.step()

        linear_optimizer.zero_grad()
        loss_label.backward()
        linear_optimizer.step()

        total_loss += loss.item()
    
        if (batch_idx + 1) % log_interval == 0:

            ist_transformer.eval()
            linear_head.eval()

            print(f"Epoch {epoch+1:03d} | simple loss = {total_loss / log_interval:.4f}")
            history["epoch"].append(epoch + 1)
            history["batch"].append(batch_idx + 1)
            history["loss"].append(total_loss / log_interval)

            total_loss = 0

            total = 0
            correct_star = 0.0
            correct = 0.0
            correct_static = 0.0
            correct_sup = 0.0
            correct_sup_static = 0.0

            correct = 0.0
            running_label = 0.0
            running_z_pos = 0.0
            running_z_pos_sup = 0.0

            running_cosine_sim = 0.0
            running_cosine_sim_sup = 0.0

            running_loss_shift = 0.0
            running_loss_shift_sup = 0.0
            running_loss_shift_ref = 0.0

            val_iter = iter(val_loader)                

            with torch.no_grad():
                for n_val in range(5):
                    features, sxs, sys_, labels = next(val_iter)
                    #features  : (B, n_saccades_max, 768)
                    features = features.to(device)
                    labels   = labels.to(device)
                    sxs   = sxs.to(device)
                    sys_   = sys_.to(device)

                    # Génère des indices aléatoires pour chaque échantillon du batch
                    # Shape : (batch_size, k)
                    batch_size, n = sxs.shape

                    if pos_supervised:
                        logits = z_linear_head(features.view(batch_size * n_saccades_max, -1))   # (B*n_sac, 1000)
                        logits = logits.view(batch_size, n_saccades_max, 1000)                    # (B, n_sac, 1000)

                        # log-vraisemblance du label correct pour chaque saccade (cf. entraînement)
                        correct_logits = logits.log_softmax(dim=-1)[torch.arange(batch_size), :, labels]   # (B, n_sac)
                        # meilleure saccade
                        i_star = correct_logits.argmax(dim=1)                            # (B,)
                        # coordonnées
                        x_star = sxs[torch.arange(batch_size), i_star]                          # (B,)
                        y_star = sys_[torch.arange(batch_size), i_star]                           # (B,)
                        z_star = features[torch.arange(batch_size), i_star, :]                           # (B,)

                    perms = torch.stack([torch.randperm(n_saccades_max) for _ in range(batch_size)])

                    b_teacher = n_uplet_teacher
                    idx_t = perms[:, :b_teacher] 
                    b_probes = b_teacher + 1
                    idx_probes = perms[:, b_teacher:b_probes] 
                    assert b_probes <= n_saccades_max

                    features_t = features[torch.arange(batch_size).unsqueeze(1), idx_t, :].to(device)  # (batch_size, k, 768)

                    x_probes = sxs[torch.arange(batch_size).unsqueeze(1), idx_probes].to(device)
                    y_probes = sys_[torch.arange(batch_size).unsqueeze(1), idx_probes].to(device)
                    probe_targets = torch.stack([x_probes, y_probes], dim=2)                    # (B, n_probes, 2) 
                    z_probes = features[torch.arange(batch_size).unsqueeze(1), idx_probes, :].to(device)

                    if use_synset_embeddings:
                        mem_labels = labels
                        labels = label_to_synset_tensor[labels]   # (B,) — conversion immédiate

                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        output_t = ist_transformer(features_t[:, :n_uplet_teacher,:], None) 
                        output_t_sup = ist_transformer(features_t[:, :n_uplet_teacher,:], labels) 

                        loss = F.mse_loss(output_t[:,0,:], z_star)
                        loss_sup = F.mse_loss(output_t_sup[:,0,:], z_star)

                        cosine_sim = F.cosine_similarity(output_t[:,0,:], z_star).mean()
                        cosine_sim_sup = F.cosine_similarity(output_t_sup[:,0,:], z_star).mean()
                        
                        if use_synset_embeddings:
                            labels = mem_labels

                        ### LABEL LOSS 
                        logits_star = z_linear_head(z_star)          
                        logits_head = linear_head(output_t[:,0,:]) 
                        logits_head_static = z_linear_head(output_t[:,0,:])
                        logits_head_sup = linear_head(output_t_sup[:,0,:]) 
                        logits_head_sup_static = z_linear_head(output_t_sup[:,0,:]) 

                        loss_label = criterion(logits_head, labels)
                        loss_label_static = criterion(logits_head_static, labels)
                        loss_label_sup = criterion(logits_head_sup, labels)
                        loss_label_sup_static = criterion(logits_head_sup_static, labels)

                        ## POS LOSS
                        shift_star = star_target - probe_targets[:,0,:] 
                        shift_pred_star = mlp_shift(z_probes[:,0,:], z_star)
                        shift_pred = mlp_shift(z_probes[:,0,:], output_t[:,0,:])
                        shift_pred_sup = mlp_shift(z_probes[:,0,:], output_t_sup[:,0,:])

                        loss_shift_ref = F.mse_loss(shift_pred_star, shift_star)
                        loss_shift = F.mse_loss(shift_pred, shift_star)
                        loss_shift_sup = F.mse_loss(shift_pred_sup, shift_star)


                    if n_val == 0:
                        if pos_supervised:
                            print(f"z error = {np.sqrt(loss.item()):.3f}")   
                            print(f"z sup error = {np.sqrt(loss_sup.item()):.3f}")
                            print(f"z cosine = {cosine_sim.item():.3f}")   
                            print(f"z sup cosine = {cosine_sim_sup.item():.3f}")
                            #print(f"shift error = {np.sqrt(loss_shift.item()):.3f}")
                            #print(f"shift sup error = {np.sqrt(loss_shift_sup.item()):.3f}")
                            #print(f"shift ref error = {np.sqrt(loss_shift_ref.item()):.3f}")
                    
                    preds_star = logits_star.argmax(dim=1)
                    correct_star += (preds_star == labels).sum().item()
                    
                    preds = logits_head.argmax(dim=1)
                    correct += (preds == labels).sum().item()

                    preds_static = logits_head_static.argmax(dim=1)
                    correct_static += (preds_static == labels).sum().item()

                    running_label += loss_label.item()
                    running_z_pos += loss.item()
                    running_z_pos_sup += loss_sup.item()

                    running_cosine_sim += cosine_sim.item()
                    running_cosine_sim_sup += cosine_sim_sup.item()

                    running_loss_shift += loss_shift.item()
                    running_loss_shift_sup += loss_shift_sup.item()
                    running_loss_shift_ref += loss_shift_ref.item()

                    preds_sup = logits_head_sup.argmax(dim=1)
                    correct_sup += (preds_sup == labels).sum().item()

                    preds_sup_static = logits_head_sup_static.argmax(dim=1)
                    correct_sup_static += (preds_sup_static == labels).sum().item()

                    total += labels.size(0)

            print(f"Z star accuracy: {100 * correct_star / total:.2f}%")
            print(f"Base accuracy: {100 * correct / total:.2f}%")
            print(f"Base static accuracy: {100 * correct_static / total:.2f}%")
            print(f"Oracle accuracy: {100 * correct_sup / total:.2f}%")
            print(f"Oracle static head  accuracy: {100 * correct_sup_static / total:.2f}%")

            history["classif"].append(100 * correct / total)
            history["static classif"].append(100 * correct_static / total)
            history["sup classif"].append(100 * correct_sup / total)
            history["static sup classif"].append(100 * correct_sup_static / total)

            history["loss_label"].append(running_label / total)

            history["loss_z_pos"].append(running_z_pos * batch_size / total)
            history["loss_z_pos_sup"].append(running_z_pos_sup * batch_size / total)

            history["cosine_sim"].append(running_cosine_sim * batch_size / total)
            history["cosine_sim_sup"].append(running_cosine_sim_sup * batch_size / total)

            history["loss_shift"].append(running_loss_shift * batch_size / total)
            history["loss_shift_ref"].append(running_loss_shift_ref * batch_size / total)
            history["loss_shift_sup"].append(running_loss_shift_sup * batch_size / total)

            df = pd.DataFrame(history)
            df.to_csv(os.path.join(save_dir, "training_log.csv"), index=False)

            ist_transformer.train()
            linear_head.train()

    if epoch % 10 == 9:
        torch.save({
                "epoch": epoch,
                "history": history,
                "ist_transformer": ist_transformer.state_dict(),
                "linear_head": linear_head.state_dict(),
            },  os.path.join(save_dir, f"checkpoint_epoch{epoch+1}.pt"))

    if schedule:
        scheduler.step()


