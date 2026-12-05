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

from s3c.models.heads import WhatTransformer, AttentionPooling, ShiftPredictor #FovealSetTransformer
from s3c.data.datasets import CocoZDataset
from s3c.models.heads import  PosPredictor, ShiftPredictor2

import timm

from PIL import Image

from tqdm import tqdm

from datetime import datetime


# --- Configuration générale ---
# data_dir = val_dir = "/home/INT/dauce.e/data/Imagenet_full/val"   # Imagenet Validation set
batch_size = 256 #512 #64 #
num_workers = 12
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

embed_dim = 768
bottleneck_dim = 768

epoch_teacher = 20

zoom = 1.5
std = 0.5 / zoom 

n_sab = 4 #

n_heads = 12

n_saccades_max = 30 
n_uplet_teacher = 15
n_probes = 3

orig = False
flat = False

train_epochs = 3000
mu = 1               # spatial probe weight

alpha = 3e-5
delta = 3e-6

inv_temp = 1
stop_gradient = False

index_embeddings = True 

label_smoothing = 0.5
label_mask = 0.

residual = True
skip_ff_l = True

suffix = ""
suffix = suffix + f"_a{alpha}"
suffix = suffix + f"_d{delta}"


if stop_gradient : suffix = suffix + "_STOP"
if inv_temp != 1: suffix = suffix + f"_IT{inv_temp}"
if bottleneck_dim != 768 : suffix = suffix + f"_BOTTLE{bottleneck_dim}"

if label_smoothing != 0.:
    suffix = suffix + f"_SMOOTH{label_smoothing}"
if index_embeddings:
    suffix = suffix + "_INDEX"

if residual:
    suffix = suffix + f"_RESID"
if skip_ff_l:
    suffix = suffix + "_SKIP"

if orig: suffix = suffix + "_ORIG"
if flat: suffix = suffix + "_FLAT"

save_dir = f"../checkpoints/{datetime.now().strftime('%y%m%d')}_W_sab{n_sab}_{suffix}_t{n_uplet_teacher}_coco"

# Monter le dossier distant

if orig:
    if flat:
        train_dir = "data/COCO_Z_orig_flat/train"   # Imagenet Validation set
        val_dir = "data/COCO_Z_orig_flat/val"   # Imagenet Validation set
    else:
        train_dir = "data/COCO_Z_orig/train"   # Imagenet Validation set
        val_dir = "data/COCO_Z_orig/val"   # Imagenet Validation set
else:
    train_dir = "data/COCO_Z/train"   # Imagenet Validation set
    val_dir = "data/COCO_Z/val"   # Imagenet Validation set

train_dataset = CocoZDataset(train_dir) 
val_dataset   = CocoZDataset(val_dir) 

n_labels = 80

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


emb = None
frozen_emb = False

ist_transformer = WhatTransformer(n_heads=n_heads, n_blocks=n_sab, pretrained_embeddings=emb, residual=residual, skip_ff_l=skip_ff_l,
                                                label_smoothing=label_smoothing, label_mask=label_mask, n_classes=n_labels, frozen_emb=frozen_emb)

ist_transformer.to(device)
ist_transformer.train()

# LINEAR PROBE

linear_head = nn.Sequential(
                nn.LayerNorm(embed_dim),                  
                nn.Linear(embed_dim, n_labels),
            )

linear_head.to(device)
linear_head.train()   

# SHIFT PREDICTOR

shift_predictor = ShiftPredictor2(emb_dim=embed_dim)
shift_predictor.to(device)
shift_predictor.train()


os.makedirs(save_dir, exist_ok=True)


#if train_epochs >= 100:
#    weight_decay=3e-5
#else:
#    weight_decay=1e-4

weight_decay = 0.001 #3e-5 #0.01

optimizer = torch.optim.AdamW(
    ist_transformer.parameters(),
    lr = delta, #1e-5},
    weight_decay=0.001,  
)

'''decay, no_decay = [], []
for n, p in ist_transformer.named_parameters():
    (no_decay if p.ndim < 2 or "cls_token" in n or "embedding" in n else decay).append(p)
    
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.001}, #0.05},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=delta)'''

linear_optimizer = torch.optim.SGD(
    linear_head.parameters(), 
    lr = alpha,
    momentum = 0.9, #.98, 
    weight_decay=weight_decay, 
    nesterov = True  
)

shift_optimizer = torch.optim.AdamW(
    shift_predictor.parameters(),
    lr=alpha,
    weight_decay=weight_decay, #0.04,  
)


#scaler = torch.cuda.amp.GradScaler()
if label_smoothing:
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing, ignore_index=-1)
else:
    criterion = nn.CrossEntropyLoss()
mse = nn.MSELoss()

schedule = True
if train_epochs > 30:
    n_warm = train_epochs // 6
else:
    n_warm = 5
if schedule:
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=n_warm)
    cosine = CosineAnnealingLR(optimizer, T_max=train_epochs - n_warm)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[n_warm])
    linear_warmup = LinearLR(linear_optimizer, start_factor=0.1, end_factor=1.0, total_iters=n_warm)
    linear_cosine = CosineAnnealingLR(linear_optimizer, T_max=train_epochs - n_warm)
    linear_scheduler = SequentialLR(linear_optimizer, schedulers=[linear_warmup, linear_cosine], milestones=[n_warm])
    shift_warmup = LinearLR(shift_optimizer, start_factor=0.1, end_factor=1.0, total_iters=n_warm)
    shift_cosine = CosineAnnealingLR(shift_optimizer, T_max=train_epochs - n_warm)
    shift_scheduler = SequentialLR(shift_optimizer, schedulers=[shift_warmup, shift_cosine], milestones=[n_warm])
    

log_interval = 100

history = {"epoch": [], "batch": [], "loss": [],
        "loss_label": [], "loss_z_pos": [], 
        "cosine_sim": [], "loss_shift": [], "loss_shift_star": [],
        "classif": [], "classif_star": [],}

os.makedirs(save_dir, exist_ok=True)

global_step = 0

for epoch in range(train_epochs):  

    total_loss = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{train_epochs}")

    for batch_idx, (features, sxs, sys_, labels) in enumerate(pbar):

        #features  : (B, n_saccades_max, 768)
        features = features.to(device)
        labels   = labels.to(device)
        sxs   = sxs.to(device)
        sys_   = sys_.to(device)

        T = np.random.randint(1, 4)                       # 1, 2 ou 3 cibles pour ce batch

        valid = (labels >= 0).sum(dim=1) >= T             # images avec au moins T vues labellisées
        if not valid.any():
            continue
        features, labels = features[valid], labels[valid]

        B, n = labels.shape
        ar = torch.arange(B, device=device).unsqueeze(1)  # (B, 1)

        # mélange indépendant des n vues de chaque image
        perms = torch.stack([torch.randperm(n, device=device) for _ in range(B)])   # (B, n)
        features = features[ar, perms]                     # (B, n, 768)
        sxs  = sxs[ar, perms]
        sys_ = sys_[ar, perms]
        labels   = labels.gather(1, perms)                 # (B, n), même mélange
        has_lab  = labels >= 0

        # cibles : les T premières vues labellisées (après mélange)
        idx_lab  = (~has_lab).int().argsort(dim=1, stable=True)[:, :T]       # (B, T)
        z_star   = features[ar, idx_lab]                                     # (B, T, 768)
        lab_star = labels.gather(1, idx_lab)                                 # (B, T)

        #assert lab_star.min() >= 0 and lab_star.max() < n_labels, (lab_star.min(), lab_star.max(), n_labels)

        '''# entrées : les b_teacher premières vues SANS label
        n_unlab = (~has_lab).sum(dim=1).min().item()
        if n_unlab == 0:
            continue
        b_teacher = min(np.random.randint(1, n_uplet_teacher), n_unlab)

        order = (~has_lab).int().argsort(dim=1, descending=True, stable=True)   # non labellisées d'abord
        idx_t = order[:, :b_teacher]                                            # (B, b_teacher)
        features_t = features[ar.unsqueeze(1), idx_t]                           # (B, b_teacher, 768)'''

        # entrées : les b_teacher premières vues sans label
        n_unlab   = (~has_lab).sum(dim=1).min().item()
        b_teacher = min(np.random.randint(1, n_uplet_teacher), n_unlab)
        idx_t     = has_lab.int().argsort(dim=1, stable=True)[:, :b_teacher+2] # (B, b_teacher + 2)
        features_t = features[ar, idx_t]                                     # (B, b_teacher + 2, 768)
        idx_s = idx_t[:, -2:]   
        x, y  = sxs[ar, idx_s], sys_[ar, idx_s]                    # (B, 2) chacun
        shift_target = torch.stack([x[:, 1] - x[:, 0],
                                    y[:, 1] - y[:, 0]], dim=1)     # (B, 2)

        assert torch.isfinite(features_t).all()

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            output_t = ist_transformer(features_t[:,:-2,:], lab_star, n_targets=T)          # lab_star : (B, T)

            loss = F.mse_loss(output_t[:, :T], z_star)                # (B, T, 768)
           
            ### LABEL LOSS           
            #output_t_head = linear_head(output_t[:, :T].detach())     # (B, T, n_labels)
            output_t_head = linear_head(z_star)
            loss_label = criterion(output_t_head.reshape(-1, n_labels), lab_star.reshape(-1))

            # SHIFT LOSS
            s = shift_predictor(features_t[:, b_teacher,:], features_t[:, b_teacher+1,:])                      
            loss_shift = mse(s, shift_target)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ist_transformer.parameters(), 1.0)
        optimizer.step()

        linear_optimizer.zero_grad()
        loss_label.backward()
        linear_optimizer.step()

        shift_optimizer.zero_grad()
        loss_shift.backward()
        shift_optimizer.step()

        total_loss += loss.item()
    
        if (batch_idx + 1) % log_interval == 0:

            ist_transformer.eval()
            linear_head.eval()
            shift_predictor.eval()

            print(f"Epoch {epoch+1:03d} | simple loss = {total_loss / log_interval:.4f}")
            history["epoch"].append(epoch + 1)
            history["batch"].append(batch_idx + 1)
            history["loss"].append(total_loss / log_interval)

            total_loss = 0

            total = 0
            correct = 0.0
            correct_star = 0.0

            running_label = 0.0
            running_shift = 0.0
            running_shift_star = 0.0
            running_z_pos = 0.0

            running_cosine_sim = 0.0

            val_iter = iter(val_loader)                

            with torch.no_grad():
                for n_val in range(5):
                    features, sxs, sys_, labels = next(val_iter)
                    #features  : (B, n_saccades_max, 768)
                    features = features.to(device)
                    labels   = labels.to(device)
                    sxs   = sxs.to(device)
                    sys_   = sys_.to(device)

                    # écarte les images sans aucune vue labellisée
                    valid = (labels >= 0).any(dim=1)
                    if not valid.any():
                        continue
                    features, labels = features[valid], labels[valid]
                    sxs, sys_ = sxs[valid], sys_[valid]

                    B, n = labels.shape
                    ar = torch.arange(B, device=device)

                    # mélange indépendant des n vues de chaque image
                    perms = torch.stack([torch.randperm(n, device=device) for _ in range(B)])   # (B, n)
                    features = features[ar.unsqueeze(1), perms]        # (B, n, 768), vues mélangées
                    labels   = labels.gather(1, perms)                 # (B, n), même mélange
                    sxs  = sxs[ar.unsqueeze(1), perms]
                    sys_ = sys_[ar.unsqueeze(1), perms]
                    has_lab  = labels >= 0

                    # cible : la première vue labellisée (donc tirée au hasard, car mélangée)
                    j        = has_lab.int().argmax(dim=1)             # (B,) indice de la 1re vue labellisée
                    z_star   = features[ar, j]                         # (B, 768)
                    x_star = sxs[ar,  j]                          # (B,)
                    y_star = sys_[ar, j]  
                    lab_star = labels[ar, j]                           # (B,)

                    # entrées : les b_teacher premières vues SANS label
                    n_unlab = (~has_lab).sum(dim=1).min().item()
                    if n_unlab == 0:
                        continue
                    b_teacher = min(n_uplet_teacher, n_unlab)

                    order = (~has_lab).int().argsort(dim=1, descending=True, stable=True)   # non labellisées d'abord
                    idx_t = order[:, :b_teacher+2]                                            # (B, b_teacher+2)
                    features_t = features[ar.unsqueeze(1), idx_t]                           # (B, b_teacher+2, 768)
                    idx_s = order[:, b_teacher:b_teacher+2]    # (B, 2)

                    x, y  = sxs[ar.unsqueeze(1), idx_s], sys_[ar.unsqueeze(1), idx_s]                    # (B, 2) chacun
                    shift_target = torch.stack([x[:, 1] - x[:, 0],
                                                y[:, 1] - y[:, 0]], dim=1)     # (B, 2)

                    dx_star = x_star - x[:,0]
                    dy_star = y_star - y[:,0]
                    shift_star = torch.stack([dx_star, dy_star], dim=1)

                
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        output_t = ist_transformer(features_t[:,:-2,:], lab_star)

                        loss = F.mse_loss(output_t[:,0,:], z_star)

                        cosine_sim = F.cosine_similarity(output_t[:,0,:], z_star).mean()

                        ### LABEL LOSS 
                        logits_head = linear_head(output_t[:,0,:]) 
                        logits_star = linear_head(z_star) 

                        loss_label = criterion(logits_head, lab_star)      

                        # SHIFT LOSS
                        s = shift_predictor(features_t[:, b_teacher,:], features_t[:, b_teacher+1,:])                      
                        loss_shift = mse(s, shift_target)          

                        s_star = shift_predictor(features_t[:, b_teacher,:], output_t[:,0,:]) 
                        loss_shift_star = mse(s_star, shift_star)           
                                                
                                        
                    preds = logits_head.argmax(dim=1)
                    preds_star = logits_star.argmax(dim=1)
                    correct += (preds == lab_star).sum().item()
                    correct_star += (preds_star == lab_star).sum().item()

                    running_label += loss_label.item()
                    running_shift += loss_shift.item()
                    running_shift_star += loss_shift_star.item()
                    running_z_pos += loss.item()

                    running_cosine_sim += cosine_sim.item()

                    total += lab_star.size(0)

            print(f"Base accuracy: {100 * correct / total:.2f}%")

            history["classif"].append(100 * correct / total)
            history["classif_star"].append(100 * correct_star / total)

            history["loss_label"].append(running_label / total)
            history["loss_shift"].append(running_shift * batch_size / total)
            history["loss_shift_star"].append(running_shift_star * batch_size / total)

            history["loss_z_pos"].append(running_z_pos * batch_size / total)
            history["cosine_sim"].append(running_cosine_sim * batch_size / total)

            df = pd.DataFrame(history)
            df.to_csv(os.path.join(save_dir, "training_log.csv"), index=False)

            ist_transformer.train()
            linear_head.train()
            shift_predictor.train()

    if epoch % 10 == 9:
        torch.save({
                "epoch": epoch,
                "history": history,
                "ist_transformer": ist_transformer.state_dict(),
                "linear_head": linear_head.state_dict(),
                "shift_predictor": shift_predictor.state_dict(),
            },  os.path.join(save_dir, f"checkpoint.pt"))

    if schedule:
        scheduler.step()
        linear_scheduler.step()
        shift_scheduler.step()


