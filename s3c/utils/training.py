import math
import os
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
from itertools import islice

import pandas as pd

from s3c.models.student_teacher import (StudentWithYPredictor, update_ema_student_teacher, copy_student_to_vit,
                                       active_token_index, vit_forward_tokens)
from s3c.data.datasets import make_pair_dataloader, make_dataloader, FoveatedSingleDataset
from torch.utils.data import DataLoader

from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

import nltk
nltk.download('wordnet')
from nltk.corpus import wordnet as wn

from datetime import datetime


def get_parent_synset(wnid, level=2):
    """
    Remonte de `level` niveaux dans la hiérarchie WordNet.
    level=1 : parent direct
    level=2 : grand-parent (ex: 'dog' → 'canine' → 'carnivore')
    """
    synset = wn.synset_from_pos_and_offset('n', int(wnid[1:]))
    for _ in range(level):
        hypernyms = synset.hypernyms()
        if not hypernyms:
            break
        synset = hypernyms[0]
    return synset



def split_backbone_head_params(model):
    backbone = []
    head = []

    # ---- backbone global
    backbone += list(model.patch_embed.parameters())
    backbone.append(model.cls_token)
    backbone.append(model.pos_embed)
    backbone += list(model.norm.parameters())

    # ---- blocs
    for blk in model.blocks:
        backbone += list(blk.attn_x.parameters())
        backbone += list(blk.mlp_x.parameters())
        backbone += list(blk.norm1_x.parameters())
        backbone += list(blk.norm2_x.parameters())

        # head / Y branch
        head += list(blk.norm1_y.parameters())
        head += list(blk.norm2_y.parameters())
        head += list(blk.mlp_y.parameters())
        head += list(blk.cross_attn.parameters())

    # ---- têtes explicites
    head += list(model.y_proj.parameters())
    head += list(model.norm_y.parameters())

    return backbone, head


def freeze_backbone(student):
    # patch embedding
    for p in student.patch_embed.parameters():
        p.requires_grad = False

    # cls token & pos embed
    student.cls_token.requires_grad = False
    student.pos_embed.requires_grad = False

    # transformer blocks (branche image uniquement)
    for blk in student.blocks:
        for p in blk.attn_x.parameters():
            p.requires_grad = False
        for p in blk.norm1_x.parameters():
            p.requires_grad = False
        for p in blk.norm2_x.parameters():
            p.requires_grad = False
        for p in blk.mlp_x.parameters():
            p.requires_grad = False

    # norm final
    for p in student.norm.parameters():
        p.requires_grad = False

def unfreeze_backbone(student):
    for p in student.parameters():
        p.requires_grad = True

def _atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)

def _optim_path(ckpt_path):
    root, ext = os.path.splitext(ckpt_path)
    return root + "_optim" + ext   # X_checkpoint.pt -> X_checkpoint_optim.pt

def train_teacher_student_Xattn(
        dino_model, mlp, std_min, std_max,
        data_kwargs=None,
        start_center=True, layernorm=False, ablation=False,
        patch_only=False,         # le token y ne lit que les patch tokens (pas le CLS)
        drop_inactive=False,      # niveaux inactifs retirés (tokens) au lieu d'être mis à zéro (pixels)
        train_dir="", val_dir="",
        batch_size=32, device="cuda", epochs=10,
        lr=1e-4, weight_decay=1e-4, warmup_epochs=5,
        backbone_lr_scale=0.01, head_lr_scale=0.1,
        log_interval=100, val_batches=5, ema_momentum=0.999,
        save_dir="../checkpoints/checkpoints_teacher_student",
        run_name=None,            # None -> horodatage automatique
        resume_checkpoint=None,   # epoch et batch sont lus dans le checkpoint
    ):
    
    os.makedirs(save_dir, exist_ok=True)
    run_name = run_name or datetime.now().strftime("%Y%m%d")
    ckpt_path  = os.path.join(save_dir, f"{run_name}_checkpoint.pt")
    optim_path = _optim_path(ckpt_path)
    log_path   = os.path.join(save_dir, f"{run_name}_training_log.csv")

    data_kwargs = data_kwargs or {}
    val_data_kwargs = {**data_kwargs, "random_levels": False}

    # drop_inactive : le dataset renvoie la mosaïque complète, le niveau est tiré ici, un par batch,
    # et seuls les tokens des niveaux actifs sont traités (student et teacher sur la vue 1).
    n_levels = data_kwargs.get("n_levels", 4)
    random_levels = data_kwargs.get("random_levels", False)
    fixed_level = data_kwargs.get("fixed_level")
    transform = data_kwargs.get("transform", "fovea")
    if drop_inactive:
        data_kwargs = {**data_kwargs, "random_levels": False, "fixed_level": None}

    def batch_keep(img):
        """Tokens gardés pour ce batch (None = tous) : niveau aléatoire, fixe, ou complet."""
        if not drop_inactive:
            return None
        level = int(torch.randint(n_levels, (1,))) if random_levels else fixed_level
        if level is None or level >= n_levels - 1:
            return None
        n_side = img.shape[-1] // dino_student_y.patch_embed.patch_size[0]
        return active_token_index(level, n_side, n_levels, device=img.device, transform=transform)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dino_student_y = StudentWithYPredictor(deepcopy(dino_model), patch_only=patch_only).to(device)
    dino_teacher = deepcopy(dino_model).to(device)
    if not layernorm:
        dino_teacher.norm = nn.Identity()
    for p in dino_teacher.parameters():
        p.requires_grad = False

    backbone_params, head_params = split_backbone_head_params(dino_student_y)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params,  "lr": lr * backbone_lr_scale},
            {"params": head_params,      "lr": lr * head_lr_scale},
            {"params": mlp.parameters(), "lr": lr},
        ],
        weight_decay=weight_decay,
    )
    scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)

    #scaler = torch.amp.GradScaler("cuda")
    try:
        scaler = torch.amp.GradScaler("cuda")      # PyTorch >= 2.3
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler()       # PyTorch plus ancien

    # --- Chargement du checkpoint ---
    resume_epoch, resume_batch = 0, 0
    if resume_checkpoint is not None:
        ckpt = torch.load(resume_checkpoint, map_location=device)
        if ckpt.get("patch_only", False) != patch_only:
            raise ValueError(f"Reprise incohérente : checkpoint patch_only={ckpt.get('patch_only', False)}, "
                             f"config patch_only={patch_only}")
        dino_student_y.load_state_dict(ckpt["student"])
        dino_teacher.load_state_dict(ckpt["teacher"])
        mlp.load_state_dict(ckpt["mlp"])
        history = ckpt["history"]
        resume_epoch, resume_batch = ckpt["epoch"], ckpt["batch"]
        del ckpt

        optim_file = _optim_path(resume_checkpoint)
        opt = torch.load(optim_file, map_location=device) if os.path.exists(optim_file) else None
        if opt is not None and (opt["epoch"], opt["batch"]) == (resume_epoch, resume_batch):
            optimizer.load_state_dict(opt["optimizer"])
            scheduler.load_state_dict(opt["scheduler"])
            scaler.load_state_dict(opt["scaler"])
        else:
            print("État de l'optimiseur absent ou incohérent : optimiseur réinitialisé")
            for _ in range(resume_epoch):
                scheduler.step()
        del opt
        torch.cuda.empty_cache()
        print(f"Reprise à l'epoch {resume_epoch + 1}, batch {resume_batch}")
    else:
        history = {"epoch": [], "batch": [],
                   "train_loss_1": [], "val_loss_1": [],
                   "train_loss_2": [], "val_loss_2": [],
                   "train_loss_3": [], "val_loss_3": []}
    print(f"LR courante : {scheduler.get_last_lr()}")
    
    print(f"LR courante : {scheduler.get_last_lr()}")

    criterion = nn.MSELoss()
    dino_teacher.eval()

    for epoch in range(resume_epoch, epochs):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        dino_student_y.train()
        mlp.train()
        running_loss_1 = 0.0
        running_loss_2 = 0.0
        running_loss_3 = 0.0

        mult = (1 - 0.95**epoch) / (1 - 0.95**max(epochs - 1, 1))
        std = std_min + mult * (std_max - std_min)

        train_loader = make_pair_dataloader(train_dir, std, start_center=start_center, batch_size=batch_size, **data_kwargs)
        val_loader = make_pair_dataloader(val_dir, std, start_center=start_center, batch_size=batch_size, **val_data_kwargs)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (img1, img2, y_target) in enumerate(pbar):

            # --- Skip des batches déjà traités à l'epoch de reprise ---
            if epoch == resume_epoch and batch_idx < resume_batch:
                if batch_idx % 1000 == 0:
                    print(f"  Skip batch {batch_idx}/{resume_batch}...")
                del img1, img2, y_target
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            img1, img2, y_target = img1.to(device), img2.to(device), y_target.to(device)
            keep = batch_keep(img1)

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                z1_target = vit_forward_tokens(dino_teacher, img1, keep)[:, 0, :]
                z2 = dino_teacher.forward_features(img2)[:, 0, :]
            z1_target, z2 = z1_target.float(), z2.float()   # hors inference_mode, comme avant

            #z1, z2_pred = dino_student_y(img1, y_target, layernorm=layernorm)
            with torch.autocast("cuda", dtype=torch.float16):
                z1, z2_pred = dino_student_y(img1, y_target, layernorm=layernorm, keep=keep)
                y_pred = mlp(z1, z2.detach().clone())

            '''loss_align = criterion(z2_pred, z2.detach().clone())
            running_loss_1 += loss_align.item()

            #y_pred = mlp(z1, z2.detach().clone())
            loss_shift = criterion(y_pred, y_target)
            running_loss_2 += loss_shift.item()

            loss_reg = criterion(z1, z1_target.detach().clone())
            running_loss_3 += loss_reg.item()'''

            loss_align = criterion(z2_pred.float(), z2.detach().clone())
            running_loss_1 += loss_align.item()

            loss_shift = criterion(y_pred.float(), y_target)
            running_loss_2 += loss_shift.item()

            loss_reg   = criterion(z1.float(), z1_target.detach().clone())
            running_loss_3 += loss_reg.item()

            if ablation:
                loss = loss_align + loss_reg
            else:
                loss = loss_align + loss_shift + loss_reg

            optimizer.zero_grad(set_to_none=True)
            #loss.backward()
            #optimizer.step()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            update_ema_student_teacher(dino_student_y, dino_teacher, momentum=ema_momentum)

            del img1, img2, y_pred, y_target
            del z1, z1_target, z2, z2_pred
            del loss_align, loss_shift, loss_reg

            if ((batch_idx + 1) % log_interval == 0):
                avg_loss_1 = running_loss_1 / log_interval
                avg_loss_2 = running_loss_2 / log_interval
                avg_loss_3 = running_loss_3 / log_interval
                running_loss_1 = 0.0
                running_loss_2 = 0.0
                running_loss_3 = 0.0
                pbar.set_postfix({"loss 1/2": f"{avg_loss_1:.4f} / {avg_loss_2:.4f} / {avg_loss_3:.4f}"})

                dino_student_y.eval()
                mlp.eval()
                val_loss_1 = val_loss_2 = val_loss_3 = 0.0
                val_iter = iter(val_loader)
                with torch.inference_mode():
                    for _ in range(val_batches):
                        img1, img2, y_target = next(val_iter)
                        img1, img2, y_target = img1.to(device), img2.to(device), y_target.to(device)
                        z1, z2_pred = dino_student_y(img1, y_target, layernorm=layernorm)
                        z1_target = dino_teacher.forward_features(img1)[:, 0, :]
                        z2 = dino_teacher.forward_features(img2)[:, 0, :]
                        val_loss_1 += criterion(z2_pred, z2).item()
                        y_pred = mlp(z1, z2)
                        val_loss_2 += criterion(y_pred, y_target).item()
                        val_loss_3 += criterion(z1, z1_target).item()

                val_loss_1 /= val_batches
                val_loss_2 /= val_batches
                val_loss_3 /= val_batches
                print(f"Validation losses: {val_loss_1:.4f} / {val_loss_2:.4f} / {val_loss_3:.4f}")

                history["epoch"].append(epoch + 1)
                history["batch"].append(batch_idx + 1)
                history["train_loss_1"].append(avg_loss_1)
                history["train_loss_2"].append(avg_loss_2)
                history["train_loss_3"].append(avg_loss_3)
                history["val_loss_1"].append(val_loss_1)
                history["val_loss_2"].append(val_loss_2)
                history["val_loss_3"].append(val_loss_3)

                _atomic_save({
                    "epoch": epoch, "batch": batch_idx + 1,
                    "patch_only": patch_only,
                    "drop_inactive": drop_inactive,
                    "student": dino_student_y.state_dict(),
                    "teacher": dino_teacher.state_dict(),
                    "mlp": mlp.state_dict(),
                    "history": history,
                }, ckpt_path)

                _atomic_save({
                    "epoch": epoch, "batch": batch_idx + 1,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                }, optim_path)

                pd.DataFrame(history).to_csv(log_path, index=False)

                del img1, img2, y_pred, y_target
                del z1, z1_target, z2, z2_pred
                torch.cuda.empty_cache()

                dino_student_y.train()
                mlp.train()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("Peak MB:", torch.cuda.max_memory_allocated() / 1024**2)
        scheduler.step()

    if os.path.exists(optim_path):
        os.remove(optim_path)
        print(f"Fichier optimiseur supprimé : {optim_path}")
    print(f"✅ Entraînement terminé.")
    return dino_student_y, dino_teacher, mlp, history





# ══════════════════════════════════════════════════════════════════════════
# SSL « LeJEPA » : un seul réseau (student), pas de teacher ni d'EMA, régularisation Sub-JEPA
# ══════════════════════════════════════════════════════════════════════════
def train_ssl_lejepa(
        dino_model, mlp, sub_jepa, std_min, std_max,
        data_kwargs=None,
        start_center=True, layernorm=False, ablation=False,
        patch_only=False,         # le token y ne lit que les patch tokens (pas le CLS)
        drop_inactive=False,      # niveaux inactifs de la vue 1 retirés (tokens) au lieu d'être mis à zéro
        sub_jepa_lambda=0.05,     # poids de la régularisation
        stop_grad_target=False,   # ablation : z2' détaché dans la loss de prédiction
        reg_z1=False,             # SubSIGReg sur z1 (vue 1, student) et z2' calculé sans gradient
        grad_checkpoint=False,    # gradient checkpointing des blocs du student (mémoire GPU)
        train_dir="", val_dir="",
        batch_size=32, device="cuda", epochs=60,
        lr=1e-4, weight_decay=1e-4, warmup_epochs=5,
        warmup_start_factor=0.1,  # lr de départ du warmup = lr * warmup_start_factor
        backbone_lr_scale=1.0, head_lr_scale=1.0,
        log_interval=100, val_batches=5,
        save_dir="../checkpoints/checkpoints_teacher_student_SSL",
        run_name=None,            # None -> horodatage automatique
        resume_checkpoint=None,   # epoch et batch sont lus dans le checkpoint
    ):
    """Apprentissage de bout en bout à la LeJEPA / LeWM : un seul réseau, appelé student.
      z1, z2 = student(vue 1, y)       (CLS de la vue 1, token y = prédiction de la vue 2)
      z2'    = student.forward_cls(vue 2)   (CLS de la vue 2, complète)
      loss_pred = MSE(z2, z2')                         (équivalent de L2 ; z2' non détaché par défaut)
      loss_reg  = SubSIGReg({z2, z2'})                 (échantillon commun de 2B vecteurs)
      loss_inv  = MSE(mlp(z1, z2'), y)                 (modèle inverse ; gradient par z1 et z2')
      loss = loss_pred + sub_jepa_lambda * loss_reg + loss_inv      (ablation : sans loss_inv)
    reg_z1=True : loss_reg = SubSIGReg(z1) et z2' est calculé sans gradient (cible fixe à chaque pas) ;
    l'encodeur ne peut plus rendre z2' facile à prédire (pression vers l'invariance), z1 est façonné par
    SubSIGReg et le modèle inverse, et la vue 2 n'a pas de backward. stop_grad_target est alors sans objet.
    Les deux forwards partagent les poids : un seul backward sur la loss totale, les gradients des deux
    chemins s'additionnent. C'est SubSIGReg, pas un stop-gradient, qui empêche l'effondrement.
    Learning rate : warmup linéaire (warmup_epochs, depuis lr * warmup_start_factor) puis cosinus jusqu'à 0 à la dernière époque.
    Colonnes du log : loss_1 = prédiction, loss_2 = inverse, loss_3 = SubSIGReg (non pondérée).
    Le checkpoint contient "student", "mlp" et, pour les outils qui lisent un ViT timm, "teacher" :
    une copie exacte du backbone du student (pas de teacher entraîné ; "teacher_is_student_copy": True).
    """
    os.makedirs(save_dir, exist_ok=True)
    run_name = run_name or datetime.now().strftime("%Y%m%d")
    ckpt_path  = os.path.join(save_dir, f"{run_name}_checkpoint.pt")
    optim_path = _optim_path(ckpt_path)
    log_path   = os.path.join(save_dir, f"{run_name}_training_log.csv")

    data_kwargs = data_kwargs or {}
    val_data_kwargs = {**data_kwargs, "random_levels": False}

    # drop_inactive : même logique que train_teacher_student_Xattn (un niveau par batch, vue 1 seulement)
    n_levels = data_kwargs.get("n_levels", 4)
    random_levels = data_kwargs.get("random_levels", False)
    fixed_level = data_kwargs.get("fixed_level")
    transform = data_kwargs.get("transform", "fovea")
    if drop_inactive:
        data_kwargs = {**data_kwargs, "random_levels": False, "fixed_level": None}

    def batch_keep(img):
        """Tokens gardés pour ce batch (None = tous) : niveau aléatoire, fixe, ou complet."""
        if not drop_inactive:
            return None
        level = int(torch.randint(n_levels, (1,))) if random_levels else fixed_level
        if level is None or level >= n_levels - 1:
            return None
        n_side = img.shape[-1] // student.patch_embed.patch_size[0]
        return active_token_index(level, n_side, n_levels, device=img.device, transform=transform)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    student = StudentWithYPredictor(deepcopy(dino_model), patch_only=patch_only).to(device)
    student.grad_checkpointing = grad_checkpoint
    mlp = mlp.to(device)
    sub_jepa = sub_jepa.to(device)

    # copie du backbone au format ViT timm, pour la clé "teacher" du checkpoint (non entraînée)
    vit_copy = deepcopy(dino_model)
    if not layernorm:
        vit_copy.norm = nn.Identity()
    # reste sur CPU (pas de mémoire GPU) : copy_student_to_vit copie GPU -> CPU avec copy_
    for p in vit_copy.parameters():
        p.requires_grad = False

    backbone_params, head_params = split_backbone_head_params(student)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params,  "lr": lr * backbone_lr_scale},
            {"params": head_params,      "lr": lr * head_lr_scale},
            {"params": mlp.parameters(), "lr": lr},
        ],
        weight_decay=weight_decay,
    )
    # warmup linéaire puis cosinus jusqu'à 0 à la dernière époque (pratique SSL : DINO, I-JEPA, LeJEPA)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[LinearLR(optimizer, start_factor=warmup_start_factor, total_iters=max(warmup_epochs, 1)),
                    CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_epochs, 1))],
        milestones=[max(warmup_epochs, 1)],
    )
    try:
        scaler = torch.amp.GradScaler("cuda")      # PyTorch >= 2.3
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler()       # PyTorch plus ancien

    # --- Chargement du checkpoint ---
    resume_epoch, resume_batch = 0, 0
    if resume_checkpoint is not None:
        ckpt = torch.load(resume_checkpoint, map_location=device)
        if ckpt.get("patch_only", False) != patch_only:
            raise ValueError(f"Reprise incohérente : checkpoint patch_only={ckpt.get('patch_only', False)}, "
                             f"config patch_only={patch_only}")
        student.load_state_dict(ckpt["student"])
        mlp.load_state_dict(ckpt["mlp"])
        history = ckpt["history"]
        resume_epoch, resume_batch = ckpt["epoch"], ckpt["batch"]
        del ckpt
        optim_file = _optim_path(resume_checkpoint)
        opt = torch.load(optim_file, map_location=device) if os.path.exists(optim_file) else None
        if opt is not None and (opt["epoch"], opt["batch"]) == (resume_epoch, resume_batch):
            optimizer.load_state_dict(opt["optimizer"])
            scheduler.load_state_dict(opt["scheduler"])
            scaler.load_state_dict(opt["scaler"])
        else:
            print("État de l'optimiseur absent ou incohérent : optimiseur réinitialisé")
            for _ in range(resume_epoch):
                scheduler.step()
        del opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Reprise à l'epoch {resume_epoch + 1}, batch {resume_batch}")
    else:
        history = {"epoch": [], "batch": [],
                   "train_loss_1": [], "val_loss_1": [],
                   "train_loss_2": [], "val_loss_2": [],
                   "train_loss_3": [], "val_loss_3": []}
    print(f"LR courante : {scheduler.get_last_lr()}")

    criterion = nn.MSELoss()

    def losses(img1, img2, y_target, keep, step):
        """(loss_pred, loss_inv, loss_reg), en float32."""
        z1, z2 = student(img1, y_target, layernorm=layernorm, keep=keep)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not reg_z1):
            z2p = student.forward_cls(img2, layernorm=layernorm)
        z1, z2, z2p = z1.float(), z2.float(), z2p.float()
        loss_pred = criterion(z2, z2p.detach() if stop_grad_target else z2p)
        if reg_z1:
            loss_reg = sub_jepa(z1.unsqueeze(0), step)
        else:
            loss_reg = sub_jepa(torch.stack([z2, z2p]), step)
        loss_inv = criterion(mlp(z1, z2p).float(), y_target)
        return loss_pred, loss_inv, loss_reg

    for epoch in range(resume_epoch, epochs):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        student.train()
        mlp.train()
        running = [0.0, 0.0, 0.0]

        mult = (1 - 0.95**epoch) / (1 - 0.95**max(epochs - 1, 1))
        std = std_min + mult * (std_max - std_min)

        train_loader = make_pair_dataloader(train_dir, std, start_center=start_center, batch_size=batch_size, **data_kwargs)
        val_loader = make_pair_dataloader(val_dir, std, start_center=start_center, batch_size=batch_size, **val_data_kwargs)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (img1, img2, y_target) in enumerate(pbar):
            if epoch == resume_epoch and batch_idx < resume_batch:
                if batch_idx % 1000 == 0:
                    print(f"  Skip batch {batch_idx}/{resume_batch}...")
                continue

            img1, img2, y_target = img1.to(device), img2.to(device), y_target.to(device)
            step = epoch * len(train_loader) + batch_idx          # graine des directions de SubSIGReg

            with torch.autocast("cuda", dtype=torch.float16):
                loss_pred, loss_inv, loss_reg = losses(img1, img2, y_target, batch_keep(img1), step)
            loss = loss_pred + sub_jepa_lambda * loss_reg
            if not ablation:
                loss = loss + loss_inv
            for i, l in enumerate((loss_pred, loss_inv, loss_reg)):
                running[i] += l.item()

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()          # un seul backward : gradients des deux forwards sommés
            scaler.step(optimizer)
            scaler.update()
            del img1, img2, y_target, loss, loss_pred, loss_inv, loss_reg

            if (batch_idx + 1) % log_interval == 0:
                avg = [r / log_interval for r in running]
                running = [0.0, 0.0, 0.0]
                pbar.set_postfix({"pred/inv/reg": " / ".join(f"{a:.4f}" for a in avg)})

                student.eval()
                mlp.eval()
                val = [0.0, 0.0, 0.0]
                val_iter = iter(val_loader)
                with torch.inference_mode():
                    for _ in range(val_batches):
                        img1, img2, y_target = next(val_iter)
                        img1, img2, y_target = img1.to(device), img2.to(device), y_target.to(device)
                        for i, l in enumerate(losses(img1, img2, y_target, None, 0)):
                            val[i] += l.item() / val_batches
                print(f"Train (pred/inv/reg) : {avg[0]:.4f} / {avg[1]:.4f} / {avg[2]:.4f} | "
                      f"val : {val[0]:.4f} / {val[1]:.4f} / {val[2]:.4f}")

                history["epoch"].append(epoch + 1)
                history["batch"].append(batch_idx + 1)
                for i in range(3):
                    history[f"train_loss_{i+1}"].append(avg[i])
                    history[f"val_loss_{i+1}"].append(val[i])

                copy_student_to_vit(student, vit_copy)    # copie exacte du backbone, pour la clé "teacher"
                _atomic_save({
                    "epoch": epoch, "batch": batch_idx + 1,
                    "ssl": "lejepa",
                    "patch_only": patch_only,
                    "drop_inactive": drop_inactive,
                    "sub_jepa_lambda": sub_jepa_lambda,
                    "stop_grad_target": stop_grad_target,
                    "reg_z1": reg_z1,
                    "student": student.state_dict(),
                    "teacher": vit_copy.state_dict(),
                    "teacher_is_student_copy": True,
                    "mlp": mlp.state_dict(),
                    "history": history,
                }, ckpt_path)
                _atomic_save({
                    "epoch": epoch, "batch": batch_idx + 1,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                }, optim_path)
                pd.DataFrame(history).to_csv(log_path, index=False)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                student.train()
                mlp.train()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("Peak MB:", torch.cuda.max_memory_allocated() / 1024**2)
        scheduler.step()

    if os.path.exists(optim_path):
        os.remove(optim_path)
        print(f"Fichier optimiseur supprimé : {optim_path}")
    print(f"✅ Entraînement terminé.")
    return student, mlp, history


# ══════════════════════════════════════════════════════════════════════════
# Variante auto-encodeur : L1 = reconstruction des imagettes de la vue 1 depuis le CLS
# ══════════════════════════════════════════════════════════════════════════
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)


def _quadrant_active_from_pixels(img, tol=1e-3):
    """(B, 4) bool : quadrant [global, interm., péri., fovéal] non mis à zéro par la fovéation.
    Un quadrant désactivé est noir avant normalisation, donc constant à -mean/std après."""
    black = (-torch.tensor(_IMAGENET_MEAN, device=img.device) /
             torch.tensor(_IMAGENET_STD, device=img.device)).view(1, 3, 1, 1)
    h, w = img.shape[-2] // 2, img.shape[-1] // 2
    act = []
    for q in range(4):
        r, c = divmod(q, 2)
        quad = img[:, :, r * h:(r + 1) * h, c * w:(c + 1) * w]
        act.append(((quad - black).abs() > tol).flatten(1).any(1))
    return torch.stack(act, dim=1)


def _reconstruction_loss(decoders, z, img, active, criterion):
    """L1 : somme sur les niveaux actifs de la MSE entre l'imagette 64x64 de la mosaïque et decoders[q](z).
    Un décodeur n'est appelé que si son niveau est actif pour au moins un élément du batch,
    et seulement sur ces éléments. active : (B, 4) bool."""
    h, w = img.shape[-2] // 2, img.shape[-1] // 2
    loss = z.new_zeros(())
    for q, dec in enumerate(decoders):
        m = active[:, q]
        if not m.any():
            continue
        r, c = divmod(q, 2)
        target = img[m, :, r * h:(r + 1) * h, c * w:(c + 1) * w]
        loss = loss + criterion(dec(z[m]).float(), target.float())
    return loss


def train_ts_autoencoder(
        dino_model, mlp, decoders, std_min, std_max,
        data_kwargs=None,
        start_center=True, layernorm=False, ablation=False,
        patch_only=False,         # le token y ne lit que les patch tokens (pas le CLS)
        drop_inactive=False,      # niveaux inactifs de la vue 1 retirés (tokens) au lieu d'être mis à zéro
        grad_checkpoint=False,    # gradient checkpointing des blocs du student (mémoire GPU)
        ema_momentum=0.996,       # teacher = EMA du student (initialisé au backbone pré-entraîné)
        detach_patches_warmup=False,  # pendant le warmup, la cross-attention lit les tokens image détachés
        std_warn_drop=0.6,        # avertissement si l'écart-type du teacher (z2') baisse de plus de 60 % vs la référence
        train_dir="", val_dir="",
        batch_size=32, device="cuda", epochs=10,
        lr=1e-4, weight_decay=1e-4, warmup_epochs=5,
        backbone_lr_scale=1.0, head_lr_scale=1.0,
        alpha=1e-4,               # learning rate des décodeurs CLS (L1)
        freeze_decoders=False,    # décodeurs figés (pas entraînés ; le gradient de L1 les traverse jusqu'à z1)
        log_interval=100, val_batches=5,
        save_dir="../checkpoints/checkpoints_ts_autoencoder",
        run_name=None,            # None -> horodatage automatique
        resume_checkpoint=None,   # epoch et batch sont lus dans le checkpoint
    ):
    """Teacher-student « auto-encodeur » : teacher = EMA du student, initialisé au backbone de départ
(pré-entraîné), qui sert de représentation de référence.
      z1, z2 = student(vue 1, y)         (CLS de la vue 1, token y = prédiction de la vue 2)
      z1'    = teacher(vue 1)            (mêmes niveaux actifs que le student)
      z2'    = teacher(vue 2)            (vue complète)
      L1 = MSE(z1, z1') + somme sur les niveaux actifs de la vue 1 de MSE(decoders[q](z1), imagette q)
           (ancrage au teacher + reconstruction par les décodeurs, figés si freeze_decoders)
      L2 = MSE(z2, z2')                  (forward)
      L3 = MSE(mlp(z1, z2'), y)          (modèle inverse)
    loss = L1 + L2 + L3 (ablation : L1 + L2). Le teacher ne reçoit pas de gradient ; mis à jour par EMA.
    random_levels / drop_inactive : vue 1 seulement. Mosaïque fovéale uniquement. Learning rate réglé
    à chaque batch : warmup linéaire depuis 0 sur warmup_epochs, puis cosinus jusqu'à 0.
    Colonnes du log : loss_1 = L2 (alignement), loss_2 = L3 (shift), loss_3 = MSE(z1, z1') (ancrage),
    loss_4 = reconstruction ; std_z1 / std_z2p = écart-type des CLS z1 (student) et z2' (teacher)
    (moyenne sur les 768 dimensions de l'écart-type sur le batch). Sonde : référence = première valeur
    loggée (validation) ; avertissement si celui du teacher tombe sous (1 - std_warn_drop) x la référence.
    freeze_decoders=True : décodeurs (pré-entraînés) fixes ; alpha est ignoré.
    detach_patches_warmup=True : pendant les warmup_epochs premières époques, la cross-attention lit les
    tokens image de la vue 1 détachés : L2 n'entraîne que la branche y (initialisée au hasard), le backbone
    n'évolue que par L1 et L3 ; ensuite, le gradient de L2 remonte de nouveau dans le backbone.
    """
    os.makedirs(save_dir, exist_ok=True)
    run_name = run_name or datetime.now().strftime("%Y%m%d")
    ckpt_path  = os.path.join(save_dir, f"{run_name}_checkpoint.pt")
    optim_path = _optim_path(ckpt_path)
    log_path   = os.path.join(save_dir, f"{run_name}_training_log.csv")

    data_kwargs = data_kwargs or {}
    if data_kwargs.get("transform", "fovea") != "fovea":
        raise ValueError("train_ts_autoencoder : mosaïque fovéale uniquement (transform='fovea')")
    val_data_kwargs = {**data_kwargs, "random_levels": False}

    # drop_inactive : le dataset renvoie la mosaïque complète, le niveau est tiré ici, un par batch,
    # et seuls les tokens des niveaux actifs de la vue 1 sont traités par le student.
    n_levels = data_kwargs.get("n_levels", 4)
    random_levels = data_kwargs.get("random_levels", False)
    fixed_level = data_kwargs.get("fixed_level")
    if drop_inactive:
        data_kwargs = {**data_kwargs, "random_levels": False, "fixed_level": None}

    def batch_level_and_keep(img):
        """(niveaux actifs (B, 4) bool, tokens gardés ou None) pour ce batch."""
        if not drop_inactive:
            return _quadrant_active_from_pixels(img), None       # niveaux tirés par image dans le dataset
        level = int(torch.randint(n_levels, (1,))) if random_levels else fixed_level
        if level is None or level >= n_levels - 1:
            return torch.ones(img.shape[0], 4, dtype=torch.bool, device=img.device), None
        active = torch.tensor([q >= n_levels - 1 - level for q in range(4)], device=img.device)
        n_side = img.shape[-1] // student.patch_embed.patch_size[0]
        keep = active_token_index(level, n_side, n_levels, device=img.device)
        return active.expand(img.shape[0], 4), keep

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    student = StudentWithYPredictor(deepcopy(dino_model), patch_only=patch_only).to(device)
    student.grad_checkpointing = grad_checkpoint
    mlp = mlp.to(device)
    decoders = decoders.to(device)
    for p in decoders.parameters():
        p.requires_grad = not freeze_decoders

    # teacher : ViT timm, EMA du student, initialisé au même backbone (référence)
    teacher = deepcopy(dino_model).to(device)
    if not layernorm:
        teacher.norm = nn.Identity()
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()

    backbone_params, head_params = split_backbone_head_params(student)
    groups = [
        {"params": backbone_params,  "lr": lr * backbone_lr_scale},
        {"params": head_params,      "lr": lr * head_lr_scale},
        {"params": mlp.parameters(), "lr": lr},
    ]
    if not freeze_decoders:
        groups.append({"params": decoders.parameters(), "lr": alpha})
    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
    # learning rate réglé à chaque batch (pas de scheduler) : warmup linéaire depuis 0, puis cosinus jusqu'à 0
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    def set_lr(t):
        """t : temps en époques (fractionnaire) depuis le début de l'entraînement."""
        if t < warmup_epochs:
            f = t / warmup_epochs
        else:
            f = 0.5 * (1 + math.cos(math.pi * min((t - warmup_epochs) / max(epochs - warmup_epochs, 1), 1.0)))
        for g, base in zip(optimizer.param_groups, base_lrs):
            g["lr"] = base * f

    try:
        scaler = torch.amp.GradScaler("cuda")      # PyTorch >= 2.3
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler()       # PyTorch plus ancien

    # --- Chargement du checkpoint ---
    resume_epoch, resume_batch = 0, 0
    if resume_checkpoint is not None:
        ckpt = torch.load(resume_checkpoint, map_location=device)
        if ckpt.get("patch_only", False) != patch_only:
            raise ValueError(f"Reprise incohérente : checkpoint patch_only={ckpt.get('patch_only', False)}, "
                             f"config patch_only={patch_only}")
        student.load_state_dict(ckpt["student"])
        teacher.load_state_dict(ckpt["teacher"])
        mlp.load_state_dict(ckpt["mlp"])
        decoders.load_state_dict(ckpt["decoders"])
        history = ckpt["history"]
        resume_epoch, resume_batch = ckpt["epoch"], ckpt["batch"]
        del ckpt
        optim_file = _optim_path(resume_checkpoint)
        opt = torch.load(optim_file, map_location=device) if os.path.exists(optim_file) else None
        if opt is not None and (opt["epoch"], opt["batch"]) == (resume_epoch, resume_batch):
            optimizer.load_state_dict(opt["optimizer"])
            scaler.load_state_dict(opt["scaler"])
        else:
            print("État de l'optimiseur absent ou incohérent : optimiseur réinitialisé")
        del opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Reprise à l'epoch {resume_epoch + 1}, batch {resume_batch}")
    else:
        history = {"epoch": [], "batch": [],
                   "train_loss_1": [], "val_loss_1": [],
                   "train_loss_2": [], "val_loss_2": [],
                   "train_loss_3": [], "val_loss_3": [],
                   "train_loss_4": [], "val_loss_4": []}
    print(f"LR maximales (fin du warmup) : {base_lrs}")
    for k in ("train_std_z1", "train_std_z2p", "val_std_z1", "val_std_z2p"):   # sonde d'écart-type des CLS
        history.setdefault(k, [float("nan")] * len(history["epoch"]))           # (NaN : checkpoint plus ancien)

    criterion = nn.MSELoss()
    cls_std = {}                                   # écart-types du dernier appel à losses (z1, z2')

    def losses(img1, img2, y_target, active, keep):
        """(L2 alignement, L3 shift, ancrage MSE(z1, z1'), reconstruction), en float32 ;
        écart-types dans cls_std."""
        with torch.no_grad():
            z1p = vit_forward_tokens(teacher, img1, keep)[:, 0].float()
            z2p = vit_forward_tokens(teacher, img2)[:, 0].float()
        z1, z2 = student(img1, y_target, layernorm=layernorm, keep=keep)
        z1, z2 = z1.float(), z2.float()
        cls_std["z1"] = z1.detach().std(dim=0).mean().item()
        cls_std["z2p"] = z2p.std(dim=0).mean().item()
        loss_align = criterion(z2, z2p)
        loss_shift = criterion(mlp(z1, z2p).float(), y_target)
        loss_anchor = criterion(z1, z1p)
        loss_rec = _reconstruction_loss(decoders, z1, img1, active, criterion)
        return loss_align, loss_shift, loss_anchor, loss_rec

    for epoch in range(resume_epoch, epochs):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        student.train()
        mlp.train()
        decoders.train(not freeze_decoders)
        detach = detach_patches_warmup and epoch < warmup_epochs
        for blk in student.blocks:
            blk.detach_kv = detach
        if detach_patches_warmup:
            print("Patch tokens " + ("détachés dans la cross-attention (warmup) : L2 n'entraîne que la branche y"
                                     if detach else "non détachés : L2 entraîne aussi le backbone"))
        running = [0.0, 0.0, 0.0, 0.0]
        running_std = [0.0, 0.0]

        mult = (1 - 0.95**epoch) / (1 - 0.95**max(epochs - 1, 1))
        std = std_min + mult * (std_max - std_min)

        train_loader = make_pair_dataloader(train_dir, std, start_center=start_center, batch_size=batch_size, **data_kwargs)
        val_loader = make_pair_dataloader(val_dir, std, start_center=start_center, batch_size=batch_size, **val_data_kwargs)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (img1, img2, y_target) in enumerate(pbar):
            if epoch == resume_epoch and batch_idx < resume_batch:
                if batch_idx % 1000 == 0:
                    print(f"  Skip batch {batch_idx}/{resume_batch}...")
                continue

            img1, img2, y_target = img1.to(device), img2.to(device), y_target.to(device)
            active, keep = batch_level_and_keep(img1)

            with torch.autocast("cuda", dtype=torch.float16):
                loss_align, loss_shift, loss_anchor, loss_rec = losses(img1, img2, y_target, active, keep)
            loss = loss_align + loss_anchor + loss_rec
            if not ablation:
                loss = loss + loss_shift
            for i, l in enumerate((loss_align, loss_shift, loss_anchor, loss_rec)):
                running[i] += l.item()
            running_std[0] += cls_std["z1"]
            running_std[1] += cls_std["z2p"]

            set_lr(epoch + (batch_idx + 1) / len(train_loader))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            update_ema_student_teacher(student, teacher, momentum=ema_momentum)
            del img1, img2, y_target, loss, loss_align, loss_shift, loss_anchor, loss_rec

            if (batch_idx + 1) % log_interval == 0:
                avg = [r / log_interval for r in running]
                running = [0.0, 0.0, 0.0, 0.0]
                avg_std = [r / log_interval for r in running_std]
                running_std = [0.0, 0.0]
                pbar.set_postfix({"align/shift/anchor/rec": " / ".join(f"{a:.4f}" for a in avg)})

                student.eval()
                mlp.eval()
                decoders.eval()
                val = [0.0, 0.0, 0.0, 0.0]
                val_std = [0.0, 0.0]
                val_iter = iter(val_loader)
                with torch.inference_mode():
                    for _ in range(val_batches):
                        img1, img2, y_target = next(val_iter)
                        img1, img2, y_target = img1.to(device), img2.to(device), y_target.to(device)
                        act = _quadrant_active_from_pixels(img1)
                        for i, l in enumerate(losses(img1, img2, y_target, act, None)):
                            val[i] += l.item() / val_batches
                        val_std[0] += cls_std["z1"] / val_batches
                        val_std[1] += cls_std["z2p"] / val_batches
                print("Train (align/shift/anchor/rec) : " + " / ".join(f"{a:.4f}" for a in avg)
                      + " | val : " + " / ".join(f"{v:.4f}" for v in val)
                      + f" | lr backbone {optimizer.param_groups[0]['lr']:.1e}")

                history["epoch"].append(epoch + 1)
                history["batch"].append(batch_idx + 1)
                for i in range(4):
                    history[f"train_loss_{i+1}"].append(avg[i])
                    history[f"val_loss_{i+1}"].append(val[i])
                history["train_std_z1"].append(avg_std[0])
                history["train_std_z2p"].append(avg_std[1])
                history["val_std_z1"].append(val_std[0])
                history["val_std_z2p"].append(val_std[1])

                # sonde : écart-type des CLS (validation, vues complètes) vs la première valeur loggée
                ref = [next(v for v in history[k] if v == v) for k in ("val_std_z1", "val_std_z2p")]
                ratio = [v / r if r > 0 else float("nan") for v, r in zip(val_std, ref)]
                print(f"Écart-type CLS (val) teacher z2' : {val_std[1]:.4f} ({100 * ratio[1]:.0f} % de la référence) | "
                      f"student z1 : {val_std[0]:.4f} ({100 * ratio[0]:.0f} % de la référence, "
                      f"{100 * val_std[0] / max(val_std[1], 1e-12):.0f} % du teacher)")
                if ratio[1] < 1 - std_warn_drop:
                    print(f"⚠️  ATTENTION : l'écart-type du teacher a baissé de plus de {100 * std_warn_drop:.0f} % "
                          f"({ref[1]:.4f} -> {val_std[1]:.4f} ; student : {val_std[0]:.4f}) : possible "
                          f"effondrement d'échelle des embeddings.")

                _atomic_save({
                    "epoch": epoch, "batch": batch_idx + 1,
                    "autoencoder": True,
                    "patch_only": patch_only,
                    "drop_inactive": drop_inactive,
                    "ema_momentum": ema_momentum,
                    "detach_patches_warmup": detach_patches_warmup,
                    "freeze_decoders": freeze_decoders,
                    "student": student.state_dict(),
                    "teacher": teacher.state_dict(),
                    "mlp": mlp.state_dict(),
                    "decoders": decoders.state_dict(),
                    "history": history,
                }, ckpt_path)
                _atomic_save({
                    "epoch": epoch, "batch": batch_idx + 1,
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                }, optim_path)
                pd.DataFrame(history).to_csv(log_path, index=False)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                student.train()
                mlp.train()
                decoders.train(not freeze_decoders)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("Peak MB:", torch.cuda.max_memory_allocated() / 1024**2)

    if os.path.exists(optim_path):
        os.remove(optim_path)
        print(f"Fichier optimiseur supprimé : {optim_path}")
    print(f"✅ Entraînement terminé.")
    return student, mlp, decoders, history


# ══════════════════════════════════════════════════════════════════════════
# Régularisations SSL (restaurées depuis de2725c^, utilisées par les scripts *_semi_z_*)
# ══════════════════════════════════════════════════════════════════════════
def sigreg(x, global_step, num_slices=256):
    """
    SIGReg — version single-GPU (LeJEPA officiel simplifié).
    
    x           : (N, D) embeddings float32
    global_step : entier — seed pour synchroniser les projections
                  entre context et target (même A pour les deux)
    num_slices  : nombre de directions de projection (256 dans le papier)
    """
    N, D = x.shape

    # ── 1. Directions de projection ───────────────────────────────────
    # Seed fixé par global_step : même A si on appelle sigreg(x_c) 
    # puis sigreg(x_t) au même step — cohérence entre les deux appels
    g = torch.Generator(device=x.device)
    g.manual_seed(global_step)
    A = torch.randn(D, num_slices, generator=g, device=x.device,
                    dtype=x.dtype)
    A /= A.norm(p=2, dim=0)                    # colonnes unitaires

    # ── 2. Points d'intégration et cible théorique ────────────────────
    t      = torch.linspace(-5, 5, 17, device=x.device, dtype=x.dtype)
    exp_f  = torch.exp(-0.5 * t ** 2)          # CF de N(0,1) + fenêtre gaussienne

    # ── 3. Fonction caractéristique empirique ─────────────────────────
    # x @ A  : (N, num_slices)      — projections scalaires
    # .unsqueeze(2) * t : (N, num_slices, 17)  — produits t·projection
    x_t = (x @ A).unsqueeze(2) * t             # (N, num_slices, 17)
    ecf = torch.exp(1j * x_t).mean(dim=0)      # (num_slices, 17) — moyenne batch

    # ── 4. Écart pondéré à la cible ───────────────────────────────────
    err = (ecf - exp_f).abs().square() * exp_f  # (num_slices, 17)

    # ── 5. Intégration par trapèzes, normalisée par N ─────────────────
    loss = torch.trapezoid(err, t, dim=1) * N   # (num_slices,)

    return loss.mean()                          # scalaire


class SubSIGReg(nn.Module):
    """Multi-Subspace Gaussian Regularization (Sub-JEPA, Zhao et al. 2026, arXiv:2605.09241, §3.2-3.3).

    Au lieu d'imposer une gaussienne isotrope à tout l'espace latent (SIGReg), on projette les
    embeddings sur K sous-espaces de dimension d_s par des projections aléatoires figées
    P_k (d_s x D, lignes orthonormées), et on applique le test d'Epps-Pulley dans chaque sous-espace :
      z^(k) = P_k z,   z^(k,m) = <z^(k), u^(m)>,   loss = 1/(K M) somme_k somme_m T(k, m)   (éq. 7)
    - P_k : chaque P_k est tirée indépendamment (matrice gaussienne -> QR -> transposée), comme dans
      l'article ; les sous-espaces peuvent donc se recouvrir légèrement.
      orthogonal_subspaces=True : une seule matrice orthogonale D x D découpée en K blocs, sous-espaces
      orthogonaux entre eux (variante, nécessite K * d_s <= D).
    - d_s : None -> round(D / K), comme dans l'article (768 / 12 = 64).
    - u^(m) : M = num_slices directions unitaires de R^{d_s}, les mêmes pour tous les sous-espaces,
      retirées à chaque pas (graine global_step), comme dans sigreg.
    - T : même statistique d'Epps-Pulley que sigreg (t dans [-5, 5], 17 points, poids exp(-t²/2), x N).
    Les projections sont un buffer : figées, sauvegardées dans le state_dict, suivent .to(device).
    """
    def __init__(self, emb_dim=768, n_subspaces=12, subspace_dim=None, num_slices=256,
                 n_t_points=17, seed=0, orthogonal_subspaces=False):
        super().__init__()
        ds = subspace_dim or round(emb_dim / n_subspaces)
        self.K, self.ds, self.num_slices = n_subspaces, ds, num_slices
        g = torch.Generator().manual_seed(seed)
        if orthogonal_subspaces:
            if n_subspaces * ds > emb_dim:
                raise ValueError(f"orthogonal_subspaces : K * d_s = {n_subspaces * ds} > D = {emb_dim}")
            Q, _ = torch.linalg.qr(torch.randn(emb_dim, emb_dim, generator=g))
            P = Q[:, :n_subspaces * ds].T.reshape(n_subspaces, ds, emb_dim)
        else:
            P = torch.stack([torch.linalg.qr(torch.randn(emb_dim, ds, generator=g))[0].T
                             for _ in range(n_subspaces)])
        self.register_buffer("P", P.contiguous())                         # (K, d_s, D), lignes orthonormées
        t = torch.linspace(-5, 5, n_t_points)
        self.register_buffer("t", t)
        self.register_buffer("exp_f", torch.exp(-0.5 * t ** 2))          # FC de N(0,1) + fenêtre

    def forward(self, x, global_step):
        """x : (..., D) embeddings (toutes les dimensions sauf la dernière forment l'échantillon,
        ex. (B, D) ou (N, B, D)) ; global_step : graine des directions. Retourne un scalaire."""
        x = x.float().reshape(-1, x.shape[-1])
        n = x.shape[0]
        z = torch.einsum("nd,ksd->nks", x, self.P)                        # (n, K, d_s)  éq. 4

        g = torch.Generator(device=x.device)
        g.manual_seed(int(global_step))
        u = torch.randn(self.ds, self.num_slices, generator=g, device=x.device)
        u = u / u.norm(p=2, dim=0, keepdim=True)                         # M directions unitaires, partagées

        x_t = (z @ u).unsqueeze(-1) * self.t                              # (n, K, M, T)  éq. 5
        ecf = torch.exp(1j * x_t).mean(dim=0)                              # (K, M, T)
        err = (ecf - self.exp_f).abs().square() * self.exp_f
        T = torch.trapezoid(err, self.t, dim=-1) * n                       # (K, M)  éq. 6
        return T.mean()                                                    # éq. 7


def vicReg_seed(z):
    """
    z: Tenseur de taille [B, k, d]
        B = Taille du batch
        k = Les k vecteurs latents (z1, z2, z3,...), dont o,n renforce la "diversité"
        d = Dimension de chaque vecteur latent
    """
    B, k, d = z.shape 
    
    # 1. CENTRAGE de chaque vecteur z_i sur sa dimension d
    # On centre par rapport à la moyenne des features pour stabiliser le calcul
    z_centered = z - z.mean(dim=-1, keepdim=True)
    
    # 2. CALCUL DE LA MATRICE DE COVARIANCE (B, k, k)
    # On fait le produit matriciel entre les aspects pour chaque élément du batch
    # (B, k, d) x (B, d, k) -> (B, k, k)
    # Chaque matrice 3x3 représente les corrélations entre z1, z2 et z3 pour une scène donnée.
    cov_matrices = torch.bmm(z_centered, z_centered.transpose(1, 2)) / (d - 1)
    
    # 3. PERTE DE COVARIANCE (Hors-diagonale -> 0)
    # On crée un masque pour extraire uniquement les éléments hors-diagonale
    mask = ~torch.eye(k, dtype=torch.bool, device=z.device) # Matrice kxk avec False sur la diagonale
    mask_batch = mask.unsqueeze(0).expand(B, -1, -1)        # Étendu à la taille du batch (B, k, k)
    
    # On isole les éléments hors-diagonale, on les élève au carré, et on fait la moyenne
    off_diag_elements = cov_matrices[mask_batch]
    loss_cov = torch.mean(off_diag_elements ** 2)
    
    # 4. PERTE DE VARIANCE (Diagonale -> gamma)
    # Pour éviter l'effondrement (z1=z2=z3=0), on force la variance de chaque z_i à être >= gamma
    # On calcule l'écart-type de chaque vecteur z_i (taille [B, k])
    std = torch.sqrt(z.var(dim=-1) + 1e-4)
    loss_var = torch.mean(torch.clamp(1 - std, min=0.0))
    
    # Perte totale combinée
    total_loss = loss_cov + loss_var
    
    return total_loss


def _vit_cls(vit, x, layernorm=False, keep=None):
    """CLS de sortie d'un ViT timm ; layernorm=False : sans la norme finale, comme le z1 du student.
    keep : tokens gardés après le pos embed (drop_inactive), None = tous."""
    x = vit._pos_embed(vit.patch_embed(x))
    if keep is not None:
        x = x.index_select(1, keep)
    x = getattr(vit, "patch_drop", nn.Identity())(x)
    x = getattr(vit, "norm_pre", nn.Identity())(x)
    x = vit.blocks(x)
    return (vit.norm(x) if layernorm else x)[:, 0]


def pretrain_autoencoder(
        vit, decoders, std,
        zoom=1.5, transform="fovea", resolution=128,
        layernorm=False,
        random_levels=False,      # niveau de fovéation tiré au hasard (comme la vue 1 du teacher-student)
        drop_inactive=False,      # niveau tiré par batch, tokens inactifs retirés (sinon : par image, pixels à zéro)
        n_levels=4,
        train_dir="", val_dir="", num_workers=4, limit=None,
        batch_size=64, device="cuda", epochs=60,
        lr=1e-4, weight_decay=1e-4, warmup_epochs=5,
        alpha=1e-4,               # learning rate des décodeurs CLS
        log_interval=100, val_batches=5,
        save_dir="../checkpoints/checkpoints_ts_autoencoder",
        run_name=None,
        resume_checkpoint=None,
    ):
    """Pré-entraînement auto-encodeur du backbone ViT seul (ni token y, ni modèle inverse, ni teacher).
    Une vue par image, centre ~ N(0, std) fixe (pas de curriculum) ;
    loss = somme sur les niveaux actifs de MSE(decoders[q](CLS), imagette q).
    random_levels=False : vue complète (4 niveaux actifs). random_levels=True : niveau tiré au hasard,
    par batch avec drop_inactive (tokens inactifs retirés), sinon par image (niveaux inactifs mis au noir).
    Learning rate : warmup linéaire (warmup_epochs) puis décroissance cosinus jusqu'à 0 à la dernière époque.
    La validation se fait sur des vues complètes.
    Le checkpoint ({run_name}_pretrain_checkpoint.pt) contient le backbone ("backbone", state_dict du ViT
    timm, pos embed fovéal compris) et les décodeurs, à charger dans train_teacher_student_autoencoder.py.
    """
    if transform != "fovea":
        raise ValueError("pretrain_autoencoder : mosaïque fovéale uniquement (transform='fovea')")
    os.makedirs(save_dir, exist_ok=True)
    run_name = run_name or datetime.now().strftime("%Y%m%d")
    ckpt_path  = os.path.join(save_dir, f"{run_name}_pretrain_checkpoint.pt")
    optim_path = _optim_path(ckpt_path)
    log_path   = os.path.join(save_dir, f"{run_name}_pretrain_training_log.csv")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vit = vit.to(device)
    decoders = decoders.to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": vit.parameters(),      "lr": lr},
            {"params": decoders.parameters(), "lr": alpha},
        ],
        weight_decay=weight_decay,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[LinearLR(optimizer, start_factor=0.1, total_iters=max(warmup_epochs, 1)),
                    CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_epochs, 1))],
        milestones=[max(warmup_epochs, 1)],
    )
    try:
        scaler = torch.amp.GradScaler("cuda")      # PyTorch >= 2.3
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler()       # PyTorch plus ancien

    resume_epoch, resume_batch = 0, 0
    if resume_checkpoint is not None:
        ckpt = torch.load(resume_checkpoint, map_location=device)
        vit.load_state_dict(ckpt["backbone"])
        decoders.load_state_dict(ckpt["decoders"])
        history = ckpt["history"]
        resume_epoch, resume_batch = ckpt["epoch"], ckpt["batch"]
        del ckpt
        optim_file = _optim_path(resume_checkpoint)
        opt = torch.load(optim_file, map_location=device) if os.path.exists(optim_file) else None
        if opt is not None and (opt["epoch"], opt["batch"]) == (resume_epoch, resume_batch):
            optimizer.load_state_dict(opt["optimizer"])
            scheduler.load_state_dict(opt["scheduler"])
            scaler.load_state_dict(opt["scaler"])
        else:
            print("État de l'optimiseur absent ou incohérent : optimiseur réinitialisé")
            for _ in range(resume_epoch):
                scheduler.step()
        del opt
        print(f"Reprise à l'epoch {resume_epoch + 1}, batch {resume_batch}")
    else:
        history = {"epoch": [], "batch": [], "train_loss": [], "val_loss": []}
    print(f"LR courante : {scheduler.get_last_lr()}")

    def loader(root):
        ds = FoveatedSingleDataset(root, zoom=zoom, transform=transform, output_size=resolution,
                                   level=None, center=None, std=std, limit=limit)
        return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    train_loader, val_loader = loader(train_dir), loader(val_dir)

    criterion = nn.MSELoss()
    black = (-torch.tensor(_IMAGENET_MEAN, device=device) / torch.tensor(_IMAGENET_STD, device=device)).view(3, 1, 1)
    n_side = None

    def batch_levels(img):
        """(niveaux actifs (B, 4) bool, image éventuellement masquée, tokens gardés ou None)."""
        B = img.shape[0]
        if not random_levels:
            return torch.ones(B, 4, dtype=torch.bool, device=device), img, None
        q = torch.arange(4, device=device)
        if drop_inactive:
            level = int(torch.randint(n_levels, (1,)))
            active = (q >= n_levels - 1 - level).expand(B, 4)
            keep = None
            if level < n_levels - 1:
                keep = active_token_index(level, n_side, n_levels, device=device)
            return active, img, keep
        level = torch.randint(n_levels, (B, 1), device=device)        # un niveau par image
        active = q[None] >= n_levels - 1 - level
        img = img.clone()
        h, w = img.shape[-2] // 2, img.shape[-1] // 2
        for k in range(4):
            r, c = divmod(k, 2)
            img[~active[:, k], :, r * h:(r + 1) * h, c * w:(c + 1) * w] = black
        return active, img, None

    for epoch in range(resume_epoch, epochs):
        vit.train()
        decoders.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (img, _) in enumerate(pbar):
            if epoch == resume_epoch and batch_idx < resume_batch:
                continue
            img = img.to(device)
            if n_side is None:
                n_side = img.shape[-1] // vit.patch_embed.patch_size[0]
            active, img, keep = batch_levels(img)

            with torch.autocast("cuda", dtype=torch.float16):
                z = _vit_cls(vit, img, layernorm, keep)
                loss = _reconstruction_loss(decoders, z, img, active, criterion)
            running += loss.item()

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            del img, z, loss

            if (batch_idx + 1) % log_interval == 0:
                avg = running / log_interval
                running = 0.0
                vit.eval()
                decoders.eval()
                val_loss = 0.0
                val_iter = iter(val_loader)
                with torch.inference_mode():
                    for _ in range(val_batches):
                        img, _ = next(val_iter)
                        img = img.to(device)
                        act = torch.ones(img.shape[0], 4, dtype=torch.bool, device=device)
                        val_loss += _reconstruction_loss(decoders, _vit_cls(vit, img, layernorm),
                                                         img, act, criterion).item()
                val_loss /= val_batches
                pbar.set_postfix({"rec": f"{avg:.4f}"})
                print(f"Reconstruction train / val : {avg:.4f} / {val_loss:.4f}")

                history["epoch"].append(epoch + 1)
                history["batch"].append(batch_idx + 1)
                history["train_loss"].append(avg)
                history["val_loss"].append(val_loss)

                _atomic_save({
                    "epoch": epoch, "batch": batch_idx + 1,
                    "pretrain": True, "layernorm": layernorm,
                    "backbone": vit.state_dict(),
                    "decoders": decoders.state_dict(),
                    "history": history,
                }, ckpt_path)
                _atomic_save({
                    "epoch": epoch, "batch": batch_idx + 1,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                }, optim_path)
                pd.DataFrame(history).to_csv(log_path, index=False)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                vit.train()
                decoders.train()

        scheduler.step()

    if os.path.exists(optim_path):
        os.remove(optim_path)
    print(f"✅ Pré-entraînement terminé : {ckpt_path}")
    return vit, decoders, history



@torch.no_grad()
def _evaluate(dino_model, linear_head, loader, criterion, device, amp_dtype, use_amp, max_batches=None):
    """Loss et top-1 (%) sur max_batches batchs du loader (None = tout le loader)."""
    linear_head.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for i, (mosaics, _, _, _, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        mosaics, labels = mosaics.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            features = dino_model(mosaics)[:, 0]
        out = linear_head(features.float())
        loss_sum += criterion(out, labels).item() * labels.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    linear_head.train()
    return loss_sum / total, 100.0 * correct / total
 
 
def train_linear_head(
    dino_model,
    linear_head,
    std,
    n_uplet=1,
    start_center=False,
    train_dir="",
    val_dir="",
    data_kwargs=None,
    batch_size=256,
    device="cuda",
    epochs=20,
    lr=0.01,
    momentum=0.9,
    weight_decay=1e-4,
    nesterov=True,
    warmup_epochs=5,
    warmup_start_factor=0.1,
    amp="float16",            # backbone gelé : "float16" | "bfloat16" | "none" (la tête reste en fp32)
    log_interval=100,
    val_batches=20,
    final_full_val=True,
    save_dir="../checkpoints/checkpoints_teacher_student",
    run_name=None,
):
    os.makedirs(save_dir, exist_ok=True)
    run_name = run_name or datetime.now().strftime("%Y%m%d")
    ckpt_path = os.path.join(save_dir, f"{run_name}_checkpoint.pt")
    log_path = os.path.join(save_dir, f"{run_name}_training_log.csv")
 
    amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "none": None}[amp]
    use_amp = amp_dtype is not None
 
    # backbone gelé, tête entraînable
    dino_model = dino_model.to(device).eval()
    for p in dino_model.parameters():
        p.requires_grad = False
    linear_head = linear_head.to(device).train()
 
    # SGD sur la tête seule ; warmup linéaire puis cosinus, avancé à chaque epoch
    optimizer = torch.optim.SGD([p for p in linear_head.parameters() if p.requires_grad],
                                lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[LinearLR(optimizer, start_factor=warmup_start_factor, total_iters=warmup_epochs),
                    CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs)],
        milestones=[warmup_epochs],
    )
    criterion = nn.CrossEntropyLoss()
 

    data_kwargs = {**data_kwargs, "random_levels": False}
    loader_kw = dict(std=std, n_views=n_uplet, start_center=start_center,
                     batch_size=batch_size, **(data_kwargs or {}))
    train_loader = make_dataloader(train_dir, **loader_kw)
    val_loader = make_dataloader(val_dir, **loader_kw)
 
    history = {"epoch": [], "batch": [], "train_loss": [], "val_loss": [], "val_top1": []}
 
    for epoch in range(epochs):
        running_loss = torch.zeros((), device=device)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
 
        for batch_idx, (mosaics, _, _, _, labels) in enumerate(pbar):
            mosaics, labels = mosaics.to(device, non_blocking=True), labels.to(device, non_blocking=True)
 
            with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                features = dino_model(mosaics)[:, 0]
            loss = criterion(linear_head(features.float()), labels)
 
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach()          # pas de .item() à chaque itération
 
            if (batch_idx + 1) % log_interval == 0:
                train_loss = running_loss.item() / log_interval
                running_loss.zero_()
 
                val_loss, val_top1 = _evaluate(dino_model, linear_head, val_loader, criterion,
                                               device, amp_dtype, use_amp, max_batches=val_batches)
 
                pbar.set_postfix({"loss": f"{train_loss:.4f}", "top1": f"{val_top1:.2f}%"})
                for k, v in zip(history, (epoch + 1, batch_idx + 1, train_loss, val_loss, val_top1)):
                    history[k].append(v)
                _atomic_save({"epoch": epoch, "batch": batch_idx + 1,
                             "classifier": linear_head.state_dict(), "history": history}, ckpt_path)
                pd.DataFrame(history).to_csv(log_path, index=False)
 
        scheduler.step()
 
    # validation complète finale (ajoutée à l'historique comme dernière ligne, batch = -1)
    if final_full_val:
        val_loss, val_top1 = _evaluate(dino_model, linear_head, val_loader, criterion,
                                       device, amp_dtype, use_amp)
        print(f"Validation complète : loss={val_loss:.4f} | top-1={val_top1:.2f}%")
        for k, v in zip(history, (epochs, -1, float("nan"), val_loss, val_top1)):
            history[k].append(v)
 
    _atomic_save({"epoch": epochs - 1, "batch": len(train_loader),
                 "classifier": linear_head.state_dict(), "history": history}, ckpt_path)
    pd.DataFrame(history).to_csv(log_path, index=False)
    return linear_head, history



def train_shift_predictor(
    dino_model,
    shift_predictor,
    std,
    n_uplet=1,
    start_center=False,
    train_dir="",
    val_dir="",
    data_kwargs=None,
    batch_size=256,
    device="cuda",
    epochs=20,
    lr=0.01,
    weight_decay=1e-4,
    warmup_epochs=5,
    warmup_start_factor=0.1,
    amp="float16",            # backbone gelé : "float16" | "bfloat16" | "none" (la tête reste en fp32)
    log_interval=100,
    val_batches=20,
    final_full_val=True,
    save_dir="../checkpoints/checkpoints_teacher_student",
    resume_checkpoint=None,
    run_name=None,
):
    os.makedirs(save_dir, exist_ok=True)
    run_name = run_name or datetime.now().strftime("%Y%m%d")
    ckpt_path = os.path.join(save_dir, f"{run_name}_checkpoint.pt")
    log_path = os.path.join(save_dir, f"{run_name}_training_log.csv")
 
    amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "none": None}[amp]
    use_amp = amp_dtype is not None
 
    # backbone gelé, tête entraînable
    dino_model = dino_model.to(device).eval()
    for p in dino_model.parameters():
        p.requires_grad = False
    shift_predictor = shift_predictor.to(device).train()
 
    # SGD sur la tête seule ; warmup linéaire puis cosinus, avancé à chaque epoch
    optimizer = torch.optim.AdamW(
        shift_predictor.parameters(),
        lr=lr,
        weight_decay=weight_decay, #0.04,  
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[LinearLR(optimizer, start_factor=warmup_start_factor, total_iters=warmup_epochs),
                    CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs)],
        milestones=[warmup_epochs],
    )
    mse = nn.MSELoss()
 

    data_kwargs = {**(data_kwargs or {}), "random_levels": False}
    loader_kw = dict(std=std, start_center=start_center,
                    batch_size=batch_size, **data_kwargs)

    train_loader = make_pair_dataloader(train_dir, **loader_kw)
    val_loader = make_pair_dataloader(val_dir, **loader_kw)
 
    start_epoch = 0
    history = {"epoch": [], "batch": [], "train_loss": [], "val_loss": []}
    if resume_checkpoint:
        ckpt = torch.load(resume_checkpoint, map_location=device)
        shift_predictor.load_state_dict(ckpt["shift_predictor"])   # <- nom de ta clé (voir print(ckpt.keys()))

        # historique : on garde les epochs terminées, l'epoch interrompue sera refaite
        df = pd.read_csv(log_path)
        start_epoch = int(df["epoch"].max()) - 1          # 67 -> on repart de l'epoch d'indice 66
        history = df[df["epoch"] <= start_epoch].to_dict("list")

        # scheduler : on le fait avancer du nombre d'epochs terminées
        for _ in range(start_epoch):
            scheduler.step()

    def _shift_evaluate(batches):
        shift_predictor.eval()
        total, n = 0., 0
        with torch.inference_mode():
            for img1, img2, y in batches:
                img1, img2, y = (t.to(device, non_blocking=True) for t in (img1, img2, y))
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    z1 = dino_model(img1)[:, 0]
                    z2 = dino_model(img2)[:, 0]
                total += mse(shift_predictor(z1.float(), z2.float()), y).item()
                n += 1
        shift_predictor.train()
        return total / max(n, 1)
    
    for epoch in range(start_epoch, epochs):
        running_loss = torch.zeros((), device=device)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
 
        for batch_idx, (img1, img2, y_target) in enumerate(pbar):
            img1, img2 = img1.to(device, non_blocking=True), img2.to(device, non_blocking=True)
            y_target = y_target.to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                z1 = dino_model(img1)[:, 0]
                z2 = dino_model(img2)[:, 0]
            shift_pred = shift_predictor(z1.float(), z2.float())
            loss = mse(shift_pred, y_target)
 
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach()          # pas de .item() à chaque itération
 
            if (batch_idx + 1) % log_interval == 0:
                shift_predictor.eval()
                train_loss = running_loss.item() / log_interval
                running_loss.zero_()
                val_loss = _shift_evaluate(islice(val_loader, val_batches))
                
                pbar.set_postfix({"loss": f"{train_loss:.4f}", "val_loss": f"{val_loss:.4f}"})
                for k, v in zip(history, (epoch + 1, batch_idx + 1, train_loss, val_loss)):
                    history[k].append(v)
                _atomic_save({"epoch": epoch, "batch": batch_idx + 1,
                             "shift_predictor": shift_predictor.state_dict(), "history": history}, ckpt_path)
                pd.DataFrame(history).to_csv(log_path, index=False)
                shift_predictor.train()
        scheduler.step()
 
    # validation complète finale (ajoutée à l'historique comme dernière ligne, batch = -1)
    if final_full_val:
        shift_predictor.eval()
        pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs}")

        val_loss = _shift_evaluate(tqdm(val_loader, desc="Validation complète"))
        print(f"Validation complète : loss={val_loss:.4f} ")
        for k, v in zip(history, (epochs, -1, float("nan"), val_loss)):
            history[k].append(v)
 
    _atomic_save({"epoch": epochs - 1, "batch": len(train_loader),
                 "shift_predictor": shift_predictor.state_dict(), "history": history}, ckpt_path)
    pd.DataFrame(history).to_csv(log_path, index=False)
    return shift_predictor, history