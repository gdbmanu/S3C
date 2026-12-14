import argparse
from datetime import datetime
from pathlib import Path

import yaml

from s3c.utils.config import load_config
from s3c.models.heads import  ShiftPredictor2 

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="ex: training.epochs=50")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    print(yaml.dump(cfg, sort_keys=False))

    ckpt_path = Path(cfg["teacher"]["checkpoint"] or "").expanduser()
    #if not ckpt_path.is_file():
    #    raise FileNotFoundError(f"teacher.checkpoint introuvable : {ckpt_path}")

    # imports locaux après lecture de la config
    import timm
    import torch
    import torch.nn as nn
    from s3c.models.foveated_vit import FoveatedMultiViT, build_foveated_pos_embed, build_flat_pos_embed
    from s3c.utils.training import train_shift_predictor

    m, d, t = cfg["model"], cfg["data"], cfg["training"]
    transform = m["transform"]
    if transform not in ("fovea", "flat"):
        raise ValueError(f"model.transform doit valoir 'fovea' ou 'flat', reçu : {transform!r}")
    if t["fixed_level"] is not None and not 0 <= t["fixed_level"] < len(m["scales"]):
        raise ValueError(f"training.fixed_level doit être dans [0, {len(m['scales']) - 1}] ou null")
    device = t["device"]

    # ── nom du run et dossier de sortie : le dossier du teacher ──────────
    suffix = "_checkpoint.pt"
    teacher_run = ckpt_path.name[: -len(suffix)] if ckpt_path.name.endswith(suffix) else ckpt_path.stem
    head_date = str(t["run_name"]) if t["run_name"] else datetime.now().strftime("%Y%m%d")

    run_name = f"{teacher_run}_shift_predictor_{head_date}" if not cfg["teacher"]["orig"] else f"orig_shift_predictor_{head_date}"
    if t["resume_checkpoint"]:
        run_name = Path(t["resume_checkpoint"]).name.removesuffix("_checkpoint.pt")

    save_dir = Path(t["save_dir"]).expanduser() if t["save_dir"] else ckpt_path.parent
    save_dir.mkdir(parents=True, exist_ok=True)
    if not t["resume_checkpoint"] and (save_dir / f"{run_name}_checkpoint.pt").exists():
        raise FileExistsError(f"{run_name} existe déjà : changez training.run_name pour ne pas l'écraser.")

    # ── sauvegarde de la config effectivement utilisée ───────────────────
    with open(save_dir / f"{run_name}_config.yaml", "w") as f:
        yaml.dump(cfg, f, sort_keys=False)

    # ── backbone : identique à train_teacher_student.py ──────────────────
    base_model = timm.create_model(m["name"], pretrained=m["pretrained"])
    base_model.patch_embed.strict_img_size = False
    if transform == "fovea":
        build_foveated_pos_embed(
            base_model,
            base_img_size         = m["img_size"],
            patch_size            = m["patch_size"],
            mosaic_sub_patch_grid = m["mosaic_sub_patch_grid"],
            scales                = m["scales"],
        )
    else:  # "flat"
        build_flat_pos_embed(
            base_model,
            base_img_size   = m["img_size"],
            patch_size      = m["patch_size"],
            dest_image_size = m["mosaic_size"],
        )

    # ── teacher : poids du réseau entraîné ───────────────────────────────
    teacher = FoveatedMultiViT(base_model, norm=False)   # sans norme finale : elle est placée dans la tête
    if not cfg["teacher"]["orig"]:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        missing, unexpected = teacher.model.load_state_dict(ckpt["teacher"], strict=False)
        if unexpected or any(not k.startswith("norm.") for k in missing):
            raise RuntimeError(f"Poids du teacher incompatibles : manquants={missing}, inattendus={unexpected}")
        print(f"Teacher chargé : {ckpt_path.name} (epoch {ckpt['epoch'] + 1})")

    
    shift_predictor = ShiftPredictor2(emb_dim=m["emb_dim"])

<<<<<<< HEAD

save_dir = f"../checkpoints/{datetime.now().strftime('%y%m%d')}_SHIFT_{suffix}"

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
        if flat:
            pass
        else:
            mount_point = os.path.expanduser("~/imagenet")
            try:
                os.makedirs(mount_point, exist_ok=True)
                subprocess.run(["sshfs", "dauce.e@brain-lid-004:Recherche/scripts/S3C/scripts/data/Imagenet_Z", mount_point, "-o", "reconnect"], check=True)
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
            train_dir = "data/Imagenet_Z/train"   # Imagenet Validation set
            val_dir = "data/Imagenet_Z/val"   # Imagenet Validation set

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

#  SHIFT PREDICTOR

shift_predictor = ShiftPredictor2(emb_dim=embed_dim)
shift_predictor.to(device)
shift_predictor.train()

os.makedirs(save_dir, exist_ok=True)

if train_epochs >= 100:
    weight_decay=3e-4
else:
    weight_decay=1e-3,
    
optimizer = torch.optim.AdamW(
    shift_predictor.parameters(),
    lr=alpha,
    weight_decay=weight_decay, #0.04,  
)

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


log_interval = 100

history = {"epoch": [], "batch": [], "Train loss": [], "Test loss": []}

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

        # Génère des indices aléatoires pour chaque échantillon du batch
        # Shape : (batch_size, k)
        perms = torch.stack([torch.randperm(n_saccades_max) for _ in range(batch_size)])

        idx_t = perms[:, :2]

        features_t = features[torch.arange(batch_size).unsqueeze(1), idx_t, :].to(device)  # (batch_size, k, 768)
        x = sxs[torch.arange(batch_size).unsqueeze(1),  idx_t]                          # (B,)
        y = sys_[torch.arange(batch_size).unsqueeze(1), idx_t]  
        xy = torch.stack([x, y], dim=2)
        shift_target = xy[:,1,:] -  xy[:,0,:]  

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            output_t = shift_predictor(features_t[:, 0,:], features_t[:, 1,:])                      
            loss = mse(output_t, shift_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    
        if (batch_idx + 1) % log_interval == 0:

            shift_predictor.eval()

            print(f"Epoch {epoch+1:03d} | simple loss = {total_loss / log_interval:.4f}")
            history["epoch"].append(epoch + 1)
            history["batch"].append(batch_idx + 1)
            history["Train loss"].append(total_loss / log_interval)

            total_loss = 0

            total = 0

            running_loss = 0.0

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

                    perms = torch.stack([torch.randperm(n_saccades_max) for _ in range(batch_size)])

                    idx_t = perms[:, :2] 

                    x = sxs[torch.arange(batch_size).unsqueeze(1),  idx_t]                          # (B,)
                    y = sys_[torch.arange(batch_size).unsqueeze(1), idx_t]  
                    xy = torch.stack([x, y], dim=2)
                    shift_target = xy[:,1,:] -  xy[:,0,:]  

                    features_t = features[torch.arange(batch_size).unsqueeze(1), idx_t, :].to(device)  # (batch_size, k, 768)

                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        output_t = shift_predictor(features_t[:, 0,:], features_t[:, 1,:])                      
                        loss = mse(output_t, shift_target)

                    running_loss += loss.item()

                    total += labels.size(0)


            history["Test loss"].append(running_loss / total)

            df = pd.DataFrame(history)
            df.to_csv(os.path.join(save_dir, "training_log.csv"), index=False)

            shift_predictor.train()

    if epoch % 10 == 9:
        torch.save({
                "epoch": epoch,
                "history": history,
                "shift_predictor": shift_predictor.state_dict(),
            },  os.path.join(save_dir, f"checkpoint_epoch{epoch+1}.pt"))

    if schedule:
        scheduler.step()
=======
    data_kwargs = dict(
        transform   = transform,
        resolution  = m["mosaic_size"],
        num_workers = d["num_workers"],
        limit       = d["limit"],
        fixed_level = t["fixed_level"],
        zoom        = t["zoom"],
    )

    # ── entraînement ─────────────────────────────────────────────────────
    trained = train_shift_predictor(
        dino_model          = teacher,
        shift_predictor     = shift_predictor,
        std                 = float(d["std"]),
        n_uplet             = d["n_uplet"],
        start_center        = t["start_center"],
        train_dir           = str(Path(d["train_dir"]).expanduser()),
        val_dir             = str(Path(d["val_dir"]).expanduser()),
        data_kwargs         = data_kwargs,
        batch_size          = t["batch_size"],
        device              = device,
        epochs              = t["epochs"],
        lr                  = float(t["lr"]),
        weight_decay        = float(t["weight_decay"]),
        warmup_epochs       = t["warmup_epochs"],
        warmup_start_factor = float(t["warmup_start_factor"]),
        amp                 = t["amp"],
        log_interval        = t["log_interval"],
        val_batches         = t["val_batches"],
        final_full_val      = t["final_full_val"],
        save_dir            = str(save_dir),
        resume_checkpoint = t["resume_checkpoint"],   # None => entraînement depuis zéro
        run_name          = run_name,
    )
>>>>>>> 7d495de (resolved)


if __name__ == "__main__":
    main()