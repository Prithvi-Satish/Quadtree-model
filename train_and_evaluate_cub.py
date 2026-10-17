import os
import sys
import copy
import time
import argparse
import gc
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from vit_pytorch.vit import ViT, load_pretrained_vit_weights, vit_kwargs_from_timm
from quadtree_jepa import (
    QuadtreeJEPA,
    QuadtreeClassifier,
    ScaleAwareAttentivePool,
    collate_quadtree_batch,
    scale_relative_param_groups,
    invariance_loss,
    variance_covariance_loss,
    ssl_param_groups,
)

# -----------------------------------------------------------------------------
# Configuration & Paths
# -----------------------------------------------------------------------------
DATA_DIR = "./data/cub_200_2011/CUB_200_2011"
if not os.path.exists(DATA_DIR):
    DATA_DIR = "./data/cub_200_2011"

CHECKPOINT_DIR = "./checkpoints/cub"
PLOTS_DIR      = "./plots"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,      exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -- GPU Throughput Flags (set globally, before any CUDA operation) ------------
# TF32: same accuracy as FP32 for matmuls but uses Tensor Cores -> ~2x faster.
# Safe: TF32 has 10-bit mantissa vs FP32's 23-bit, which is sufficient for ViT
# weight precision. This is the single largest untapped speedup on Ada Lovelace.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True
# cuDNN benchmark: profiles conv algorithms once per unique input shape.
# SAFE for QuadTree-JEPA: sequence length is always exactly 256 tokens.
torch.backends.cudnn.benchmark = True


# -----------------------------------------------------------------------------
# CUB-200-2011 Dataset — V3: ssl_mode + TrivialAugmentWide
# -----------------------------------------------------------------------------
class CUB200Dataset(Dataset):
    """
    CUB-200-2011 dataset loader — V4 with four augmentation modes:

      ssl_mode=True           -> DINO/I-JEPA strength SSL augmentations.
                                 Ops chosen carefully: only those that preserve
                                 relative luminance variance (QuadTree-safe).
                                 Excluded: Equalize, AutoContrast (flatten variance).
      ssl_mode=False,
        is_train=True         -> Curated safe fine-tuning augmentations.
                                 TrivialAugmentWide REMOVED — its Equalize/
                                 AutoContrast/Solarize ops destroy QuadTree's
                                 variance-based patch selection.
      force_eval_transform=True -> Always use deterministic eval transforms,
                                   regardless of is_train/ssl_mode.
                                   Used for feature extraction so cached
                                   embeddings are not randomly augmented.
      is_train=False          -> Deterministic evaluation transforms.
    """
    def __init__(self, root_dir, is_train=True, target_size=504,
                 ssl_mode=False, force_eval_transform=False):
        self.root_dir    = root_dir
        self.is_train    = is_train
        self.target_size = target_size
        self.ssl_mode    = ssl_mode
        self.samples     = []

        images_dir  = os.path.join(root_dir, "images")
        split_file  = os.path.join(root_dir, "train_test_split.txt")
        images_file = os.path.join(root_dir, "images.txt")
        labels_file = os.path.join(root_dir, "image_class_labels.txt")

        if os.path.exists(split_file) and os.path.exists(images_file) and os.path.exists(labels_file):
            with open(images_file) as f:
                id_to_image = {l.split()[0]: l.split()[1] for l in f}
            with open(labels_file) as f:
                id_to_label = {l.split()[0]: int(l.split()[1]) - 1 for l in f}  # 0-indexed
            with open(split_file) as f:
                for line in f:
                    img_id, split = line.split()
                    if (split == '1') == is_train:
                        rel_path  = id_to_image[img_id]
                        full_path = os.path.join(images_dir, rel_path)
                        label     = id_to_label[img_id]
                        if os.path.exists(full_path):
                            self.samples.append((full_path, label))
        else:
            # Fallback directory walker
            if os.path.exists(images_dir):
                classes = sorted([d for d in os.listdir(images_dir)
                                   if os.path.isdir(os.path.join(images_dir, d))])
                for label_idx, class_name in enumerate(classes):
                    folder  = os.path.join(images_dir, class_name)
                    files   = sorted(os.listdir(folder))
                    split_i = int(len(files) * 0.5)
                    sel     = files[:split_i] if is_train else files[split_i:]
                    for fn in sel:
                        self.samples.append((os.path.join(folder, fn), label_idx))

        # -- Build transform --
        eval_transform = T.Compose([
            T.Resize((target_size, target_size),
                      interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        if force_eval_transform:
            # -- SILENT BUG FIX (V4): feature extraction must use deterministic
            #    transforms. eval_train_loader previously used is_train=True which
            #    triggered TrivialAugmentWide -> each run cached different random
            #    augmented features -> linear probe accuracy varied by +/-2-3%.
            self.transform = eval_transform

        elif is_train and ssl_mode:
            # -- DINO/I-JEPA SSL augmentation stack --
            # QuadTree-SAFE ops only:
            #   [OK] RandomResizedCrop — preserves relative variance ranking
            #   [OK] ColorJitter — shifts luminance uniformly, ranking preserved
            #   [OK] GaussianBlur — reduces all variance proportionally, ranking preserved
            #   [OK] RandomGrayscale — changes channels, luminance map barely affected
            #   [OK] RandomHorizontalFlip — mirrors coordinates, variance identical
            #   [X] RandomSolarize REMOVED — inverts pixels above threshold, creates
            #      artificial variance spikes at the threshold boundary, misleading
            #      QuadTree into splitting regions based on inversion artifacts
            self.transform = T.Compose([
                T.Resize((target_size + 32, target_size + 32),
                          interpolation=T.InterpolationMode.BILINEAR),
                T.RandomResizedCrop(target_size, scale=(0.3, 1.0), ratio=(0.75, 1.33),
                                    interpolation=T.InterpolationMode.BILINEAR),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomApply([
                    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)
                ], p=0.8),
                T.RandomGrayscale(p=0.2),
                T.RandomApply([T.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.5),
                # Solarize intentionally EXCLUDED — see docstring above
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        elif is_train:
            # -- SAFE curated fine-tuning augmentations --
            # TrivialAugmentWide REMOVED — its Equalize / AutoContrast / Solarize
            # operations flatten the luminance histogram, making all 64 Level-0
            # patches have nearly identical variance. QuadTree then splits
            # essentially at random (~1/7 of training images ruined per epoch).
            #
            # Replacement: geometric + mild photometric transforms only.
            # All ops below preserve the RELATIVE variance ranking across patches.
            self.transform = T.Compose([
                T.Resize((target_size, target_size),
                          interpolation=T.InterpolationMode.BILINEAR),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=15),
                T.RandomAffine(degrees=0, translate=(0.1, 0.1),
                                interpolation=T.InterpolationMode.BILINEAR),
                T.RandomApply([
                    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)
                ], p=0.5),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        else:
            self.transform = eval_transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            tensor = self.transform(img.convert('RGB'))
        return tensor, label


def compute_class_weights(dataset, num_classes=200):
    labels  = [s[1] for s in dataset.samples]
    counts  = torch.bincount(torch.tensor(labels), minlength=num_classes)
    weights = 1.0 / (counts.float() + 1e-5)
    return (weights / weights.sum() * num_classes).to(device)


def apply_mixup_or_cutmix(img1, label1, img2, label2,
                           alpha_mixup=0.8, alpha_cutmix=1.0, prob_cutmix=0.5):
    if torch.rand(1).item() < prob_cutmix:
        lam     = np.random.beta(alpha_cutmix, alpha_cutmix)
        _, H, W = img1.shape
        cut_rat = np.sqrt(1.0 - lam)
        cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
        cx, cy  = np.random.randint(W), np.random.randint(H)
        x1 = np.clip(cx - cut_w // 2, 0, W); x2 = np.clip(cx + cut_w // 2, 0, W)
        y1 = np.clip(cy - cut_h // 2, 0, H); y2 = np.clip(cy + cut_h // 2, 0, H)
        mixed       = img1.clone()
        mixed[:, y1:y2, x1:x2] = img2[:, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (H * W))
    else:
        lam   = np.random.beta(alpha_mixup, alpha_mixup)
        mixed = lam * img1 + (1.0 - lam) * img2
    return mixed, label1, label2, lam


# -----------------------------------------------------------------------------
# LR Scheduler: Linear Warmup -> Cosine Annealing
# -----------------------------------------------------------------------------
def get_warmup_cosine_scheduler(optimizer, warmup_epochs, total_epochs, min_lr_ratio=1e-3):
    """Linear warmup for `warmup_epochs` then cosine decay to min_lr_ratio * base_lr."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return 0.5 * (1.0 + np.cos(np.pi * progress)) * (1.0 - min_lr_ratio) + min_lr_ratio
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# -----------------------------------------------------------------------------
# Phase 1: High-Throughput Self-Supervised Pre-Training
# -----------------------------------------------------------------------------
def run_pretraining(model, train_loader, epochs=100, lr=1e-4, accum_steps=1, resume=False, is_pretrained=True,
                    bridge_lr=None, warmup_epochs=10, ckpt_every=5):
    print("\n" + "=" * 70)
    print("      PHASE 1: QUADTREE-JEPA HIGH-THROUGHPUT PRE-TRAINING (CUB-200)")
    print("=" * 70)
    batch_sz    = getattr(train_loader, 'batch_size', 1) or 1
    effective_b = batch_sz * accum_steps
    WARMUP_EPOCHS    = warmup_epochs   # linear LR warmup before cosine decay (default 10)
    MOM_START        = 0.996  # EMA momentum at epoch 0
    MOM_END          = 0.999  # EMA momentum at epoch N (cosine annealed up)
    print(f"Device: {device} | Epochs: {epochs} | Batch: {batch_sz} | Effective: {effective_b}")
    print(f"Warmup: {WARMUP_EPOCHS} epochs | EMA momentum: {MOM_START}->{MOM_END} (cosine)")
    print("Objective (V6): 25*cosine invariance + image-level VICReg (mu=25, nu=1) | EMA teacher bridge+encoder")
    print("SSL Aug: RandomResizedCrop(scale=0.3-1.0) + GaussianBlur [Solarize excluded]\n")

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if is_pretrained:
        # Differential LRs: lower for pre-trained backbone to preserve visual features,
        # higher for newly initialized bridge / predictor / expander. V6: no weight decay
        # on biases, norms, embeddings, mask token (see ssl_param_groups).
        optimizer = torch.optim.AdamW(ssl_param_groups(model, backbone_lr=2e-5, new_lr=2e-4, bridge_lr=bridge_lr))
        print("  Optimizer: Differential LRs (Backbone: 2e-5, Bridge/Predictor/Expander: 2e-4)")
    else:
        optimizer = torch.optim.AdamW(ssl_param_groups(model, backbone_lr=lr, new_lr=lr))

    # V4: SSL now has 10-epoch linear warmup then cosine decay.
    # Previously: flat CosineAnnealingLR with no warmup — large random gradients
    # at epoch 1 with lr=1e-4 could destabilize the 12-layer ViT early on.
    def ssl_lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return float(epoch + 1) / float(WARMUP_EPOCHS)
        progress = float(epoch - WARMUP_EPOCHS) / float(max(1, epochs - WARMUP_EPOCHS))
        return 0.5 * (1.0 + np.cos(np.pi * progress)) * (1.0 - 1e-6) + 1e-6
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, ssl_lr_lambda)
    # V5: BF16 replaces generic FP16 AMP — Ada Lovelace SM89 has native BF16 Tensor Cores.
    # BF16 has the same numeric range as FP32 (8-bit exponent) -> no gradient overflow,
    # no GradScaler needed. FP16 (5-bit exponent) can overflow with large LRs/losses.
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler    = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))
    print(f"AMP dtype: {'BF16 (native Tensor Core, no GradScaler)' if amp_dtype == torch.bfloat16 else 'FP16 + GradScaler'}")

    start_epoch = 1
    if resume:
        target_ckpt = None
        if isinstance(resume, str) and resume.isdigit():
            target_ckpt = os.path.join(CHECKPOINT_DIR, f"jepa_cub_epoch{resume}.pt")
        elif isinstance(resume, str) and os.path.exists(resume):
            target_ckpt = resume

        if target_ckpt and os.path.exists(target_ckpt):
            candidate_ckpts = [target_ckpt]
        else:
            candidate_ckpts = [
                os.path.join(CHECKPOINT_DIR, f"jepa_cub_epoch{ep}.pt")
                for ep in range(epochs, 0, -1)
            ]

        for ep_ckpt in candidate_ckpts:
            if os.path.exists(ep_ckpt):
                try:
                    state = torch.load(ep_ckpt, map_location=device, weights_only=False)
                    if isinstance(state, dict) and 'model_state_dict' in state:
                        model.load_state_dict(state['model_state_dict'])
                        start_epoch = state.get('epoch', 1) + 1
                    else:
                        model.load_state_dict(state)
                        import re
                        m = re.search(r'epoch(\d+)', ep_ckpt)
                        start_epoch = int(m.group(1)) + 1 if m else 2
                    print(f"--> Successfully resumed weights from checkpoint: {ep_ckpt} (continuing at Epoch {start_epoch})\n")
                    for _ in range(1, start_epoch):
                        scheduler.step()
                    break
                except Exception as e:
                    print(f"Warning: could not load {ep_ckpt}: {e}")

    print("--> Preparing DataLoader batches (CPU prefetching first batch, GPU will activate in ~10-15s)...", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        model.target_encoder.eval()
        optimizer.zero_grad(set_to_none=True)

        epoch_loss = epoch_inv = epoch_var = epoch_cov = 0.0
        last_std   = 0.0
        valid_steps = 0
        start_time = time.time()

        for step, (img_tensor, _) in enumerate(train_loader):
            imgs = img_tensor.to(device, non_blocking=True)

            with torch.amp.autocast('cuda', dtype=amp_dtype):
                pred_targets, true_targets, context_out, t_len = model(imgs, bidirectional=True)

                if pred_targets is None or true_targets is None or t_len == 0:
                    continue

                # V6 objective. All three terms act on information the probe actually uses.
                # 1. Invariance (I-5): cosine distance summed over D — no 768x dilution.
                loss_inv = 25.0 * invariance_loss(pred_targets[:, :t_len], true_targets[:, :t_len])

                # 2-3. Variance / covariance over IMAGES (I-4, I-6, I-7), on the expanded
                # per-image embedding. Token-level statistics were satisfied by positional
                # variety while every image collapsed to the same vector.
                img_emb = model.image_embedding(context_out)                      # (B, E)
                if img_emb.shape[0] > 1:
                    var_raw, cov_loss = variance_covariance_loss(img_emb)
                    var_loss = 25.0 * var_raw
                else:
                    var_loss = cov_loss = torch.zeros((), device=device)

                if step % 25 == 0:  # CANARY — image-specificity monitor
                    with torch.no_grad():
                        P = F.normalize(pred_targets[:, :t_len].float(), dim=-1); T = F.normalize(true_targets[:, :t_len].float(), dim=-1)
                        match, cross = (P * T).sum(-1).mean().item(), (P * T.roll(1, 0)).sum(-1).mean().item()
                        g = context_out.float().mean(1); G = F.normalize(g, dim=-1); B_ = G.shape[0]
                        img_cos = ((G @ G.T).sum().item() - B_) / max(B_ * (B_ - 1), 1)
                        resid = ((g - g.mean(0)).norm() / g.mean(0).norm().clamp_min(1e-8) / B_ ** 0.5).item()
                        w = {k: round(m.weight.norm().item(), 2) for k, m in model.z_bridge.projections.items()}
                        print(f"[CANARY] s{step} match={match:.3f} cross={cross:.3f} img_cos={img_cos:.3f} "
                              f"resid/shared={resid:.3f} pos_gain={model.z_bridge.pos_gain.item():.3f} bridgeW={w}", flush=True)

                step_loss = (loss_inv + var_loss + cov_loss) / accum_steps

            scaler.scale(step_loss).backward()
            epoch_loss += step_loss.item() * accum_steps
            epoch_inv  += loss_inv.item()
            epoch_var  += var_loss.item()
            epoch_cov  += cov_loss.item()
            last_std    = img_emb.float().std(dim=0).mean().item()   # image-level std (I-6)
            valid_steps += 1

            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                if amp_dtype == torch.float16:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                # V4: Cosine EMA momentum schedule — starts responsive (0.996)
                # and becomes more stable late in training (0.999).
                # High momentum early = target barely updates from random init.
                # High momentum late = stable teacher, clean SSL signal.
                progress = (epoch - 1) / max(epochs - 1, 1)
                momentum = MOM_END - (MOM_END - MOM_START) * (np.cos(np.pi * progress) + 1) / 2
                model.update_target_encoder(momentum=momentum)

            # Live step progress logging (step 1, every 10 steps, and epoch end)
            if (step + 1) % 10 == 0 or (step + 1) == len(train_loader) or step == 0:
                elapsed_cur = time.time() - start_time
                steps_done  = step + 1
                avg_step_s  = elapsed_cur / steps_done
                eta_s       = avg_step_s * (len(train_loader) - steps_done)
                print(f"  [Ep {epoch:03d}/{epochs:03d} | Step {steps_done:03d}/{len(train_loader):03d}] "
                      f"Loss: {step_loss.item()*accum_steps:.3f} "
                      f"(Inv: {loss_inv.item():.2f}, Var: {var_loss.item():.2f}, Cov: {cov_loss.item():.2f}) | "
                      f"Speed: {avg_step_s:.2f}s/step | ETA: {eta_s/60:.1f}m", flush=True)

        scheduler.step()
        elapsed  = time.time() - start_time
        vs       = max(valid_steps, 1)
        progress = (epoch - 1) / max(epochs - 1, 1)
        cur_mom  = MOM_END - (MOM_END - MOM_START) * (np.cos(np.pi * progress) + 1) / 2

        print(f"\n--> Epoch [{epoch:03d}/{epochs:03d}] COMPLETE "
              f"Loss: {epoch_loss/vs:.3f} "
              f"(Inv: {epoch_inv/vs:.3f}, Var: {epoch_var/vs:.3f}, Cov: {epoch_cov/vs:.3f}) "
              f"Std: {last_std:.3f}  LR: {scheduler.get_last_lr()[0]:.2e}  "
              f"Mom: {cur_mom:.4f}  Time: {elapsed:.1f}s\n", flush=True)

        if epoch % ckpt_every == 0 or epoch == epochs:
            ckpt = os.path.join(CHECKPOINT_DIR, f"jepa_cub_epoch{epoch}.pt")
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'loss': epoch_loss / vs}, ckpt)
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "jepa_cub_latest.pt"))
            print(f"  -> Checkpoint saved: {ckpt}")

        # Free cached blocks and prevent CUDA allocator fragmentation across epochs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n[[OK]] CUB-200 Self-Supervised Pre-Training Complete!")
    return model


# -----------------------------------------------------------------------------
# Feature Extraction Cache — V3: Batched GPU forward (Bx faster)
# -----------------------------------------------------------------------------
@torch.no_grad()
def extract_cub_features(model, dataloader, cache_path, readout="mean4"):
    if os.path.exists(cache_path):
        print(f"Loading cached embeddings: {cache_path}")
        cache = torch.load(cache_path, map_location=device)
        return cache['features'], cache['labels']

    print(f"Extracting features (V3 batched) -> {cache_path} ...")
    model.eval()
    features_list, labels_list = [], []
    start = time.time()
    n_done = 0

    for idx, (imgs, lbls) in enumerate(dataloader):
        imgs = imgs.to(device, non_blocking=True)
        # V3: single batched ViT forward — replaces B serial GPU calls
        feats = model.extract_features_batch(imgs, multi_layer=True, readout=readout)   # (B, D) or (B, 2D)
        features_list.append(feats.cpu())
        labels_list.extend(lbls.tolist())
        n_done += imgs.shape[0]
        if (idx + 1) % 50 == 0 or (idx + 1) == len(dataloader):
            print(f"  -> {n_done}/{len(dataloader.dataset)} processed...")

    all_feats  = torch.cat(features_list, dim=0)
    all_labels = torch.tensor(labels_list, dtype=torch.long)
    torch.save({'features': all_feats, 'labels': all_labels}, cache_path)
    print(f"[[OK]] Extraction done in {time.time()-start:.1f}s  ({n_done} images)")
    return all_feats, all_labels


@torch.no_grad()
def extract_timm_features(model_name, dataloader, cache_path):
    """
    Extract features using a timm ViT model with its own trained patch embedding.

    WHY this exists:
      ZAxisFusionBridge is the custom patch embedding in QuadTree-JEPA. It is a
      randomly-initialized linear layer (e.g. 12288→768 for 64×64 patches).
      Even after loading ImageNet-pretrained ViT transformer block weights, the
      input to those blocks is random noise from ZAxisFusionBridge → the probe
      sees random features → ~5% (near chance for 200 classes).

      timm's ViT includes a *trained* patch embedding (Conv2d 16×16) that was
      co-optimized with the transformer blocks during ImageNet training. Using
      timm directly for the probe gives a fair upper-bound baseline: "how good
      are raw ImageNet ViT features on CUB before QuadTree fine-tuning?"

    The probe uses 224×224 inputs (standard timm resolution). Fine-tuning still
    runs through the full QuadTree path at 504×504.
    """
    if os.path.exists(cache_path):
        print(f"Loading cached timm embeddings: {cache_path}")
        cache = torch.load(cache_path, map_location=device)
        return cache['features'], cache['labels']

    try:
        import timm
    except ImportError:
        raise ImportError("timm required. Run: pip install timm")

    print(f"Building timm probe extractor: {model_name} (224px, trained patch embed)...")
    # dynamic_img_size: DINOv2 checkpoints default to 518px; this lets them take the 224px probe input
    # (16x16 = 256 tokens at patch 14). No effect for models already built for 224px.
    timm_model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(device)
    timm_model.eval()

    # timm expects 224×224; build a 224px eval transform matching ImageNet stats
    import torchvision.transforms as TT
    transform_224 = TT.Compose([
        TT.Resize(256, interpolation=TT.InterpolationMode.BICUBIC),
        TT.CenterCrop(224),
        TT.ToTensor(),
        TT.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Rebuild dataloader with 224px transform using the same underlying dataset paths
    dataset_224 = _ProbeDataset224(dataloader.dataset, transform_224)
    loader_224  = DataLoader(
        dataset_224, batch_size=dataloader.batch_size, shuffle=False,
        num_workers=dataloader.num_workers, pin_memory=True
    )

    print(f"Extracting timm features -> {cache_path} ...")
    features_list, labels_list = [], []
    start  = time.time()
    n_done = 0

    for idx, (imgs, lbls) in enumerate(loader_224):
        imgs  = imgs.to(device, non_blocking=True)
        feats = timm_model(imgs)                          # (B, 768)
        feats = F.normalize(feats, p=2, dim=-1)           # L2-normalize
        features_list.append(feats.cpu())
        labels_list.extend(lbls.tolist())
        n_done += imgs.shape[0]
        if (idx + 1) % 50 == 0 or (idx + 1) == len(loader_224):
            print(f"  -> {n_done}/{len(loader_224.dataset)} processed...")

    all_feats  = torch.cat(features_list, dim=0)
    all_labels = torch.tensor(labels_list, dtype=torch.long)
    torch.save({'features': all_feats, 'labels': all_labels}, cache_path)
    print(f"[[OK]] timm extraction done in {time.time()-start:.1f}s  ({n_done} images)")
    del timm_model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return all_feats, all_labels


class _ProbeDataset224(torch.utils.data.Dataset):
    """Thin wrapper that re-applies a different transform to an existing CUB200Dataset."""
    def __init__(self, base_dataset, transform):
        self.samples   = base_dataset.samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            tensor = self.transform(img.convert('RGB'))
        return tensor, label


# -----------------------------------------------------------------------------
# Phase 2A: Frozen Backbone Linear Probe
# -----------------------------------------------------------------------------
def evaluate_frozen_probe(train_feats, train_labels, test_feats, test_labels,
                          num_classes=200, epochs=50):
    print("\n" + "=" * 70)
    print("      PHASE 2A: FROZEN BACKBONE LINEAR PROBE (CUB-200)")
    print("=" * 70)

    tr_ds  = torch.utils.data.TensorDataset(train_feats.to(device), train_labels.to(device))
    te_ds  = torch.utils.data.TensorDataset(test_feats.to(device),  test_labels.to(device))
    tr_ld  = DataLoader(tr_ds, batch_size=64,  shuffle=True)
    te_ld  = DataLoader(te_ds, batch_size=128, shuffle=False)

    feat_dim = train_feats.shape[1]       # 768, or 1536 for the 'cls+mean4' readout
    head = nn.Sequential(
        nn.LayerNorm(feat_dim),
        nn.Linear(feat_dim, 512),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(512, num_classes)
    ).to(device)

    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        head.train()
        for x_b, y_b in tr_ld:
            optimizer.zero_grad()
            criterion(head(x_b), y_b).backward()
            optimizer.step()
        scheduler.step()

    head.eval()
    all_preds, all_tgts = [], []
    with torch.no_grad():
        for x_b, y_b in te_ld:
            all_preds.extend(torch.argmax(head(x_b), dim=1).cpu().numpy())
            all_tgts.extend(y_b.cpu().numpy())

    acc         = accuracy_score(all_tgts, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_tgts, all_preds,
                                                        average='macro', zero_division=0)
    print("\n" + "-" * 55)
    print("  [[OK]] CUB-200 FROZEN PROBE RESULTS:")
    print(f"  Top-1 Accuracy:  {acc  * 100:.2f}%")
    print(f"  Macro Precision: {prec * 100:.2f}%")
    print(f"  Macro Recall:    {rec  * 100:.2f}%")
    print(f"  Macro F1-Score:  {f1   * 100:.2f}%")
    print("-" * 55)
    return acc, prec, rec, f1


# -----------------------------------------------------------------------------
# Phase 2B: End-to-End Supervised Fine-Tuning  — V2 (LLRD + Mixup + 10-crop TTA)
# -----------------------------------------------------------------------------
def _build_llrd_optimizer(classifier, base_lr=1e-5, lr_scale=1.0):
    """
    Layer-wise LR Decay (LLRD) for ViT-Base (12 transformer blocks).

    Intuition: Earlier ViT layers encode low-level ImageNet features that are
    already well-aligned with CUB — perturbing them with a high LR causes
    catastrophic forgetting. Later layers are more task-specific and can
    tolerate (and benefit from) a higher LR to adapt to fine-grained birds.

    Decay factor 0.75 per group (empirically best for ViT-Base on fine-grained
    tasks per BEiT / DeiT-III ablations).

    Groups (low -> high LR):
      Backbone blocks 0-3   ->  base_lr * 0.75^2  (~5.6e-6 at base 1e-5)
      Backbone blocks 4-7   ->  base_lr * 0.75^1  (~7.5e-6)
      Backbone blocks 8-11  ->  base_lr * 0.75^0  (base_lr = 1e-5)
      Z-bridge              ->  base_lr * 5.0      (5e-5, newly initialised)
      Pooler + Head         ->  base_lr * 100.0    (1e-3, randomly initialised)
    """
    DECAY = 0.75
    scaled = base_lr * lr_scale

    # Identify ViT transformer block parameters by layer index
    # context_encoder is our ViT; its .transformer.layers is the block list.
    encoder = classifier.context_encoder
    # Support both nn.Sequential and einops-style attribute access
    if hasattr(encoder, 'transformer') and hasattr(encoder.transformer, 'layers'):
        blocks = list(encoder.transformer.layers)
    else:
        # Fallback: treat entire encoder as one group
        blocks = None

    param_groups = []
    if blocks is not None:
        n = len(blocks)  # should be 12 for ViT-Base
        for i, block in enumerate(blocks):
            # Decay: earlier layers get lower LR
            group_idx = i // max(1, (n // 3))   # 0, 1, or 2
            lr_i = scaled * (DECAY ** (2 - group_idx))
            param_groups.append({
                'params': list(block.parameters()),
                'lr': lr_i,
                'weight_decay': 0.05,
                'name': f'encoder_block_{i:02d}'
            })
        # Encoder non-block params (patch embed, pos embed, norm, cls token)
        block_ids = {id(p) for b in blocks for p in b.parameters()}
        other_enc = [p for p in encoder.parameters() if id(p) not in block_ids]
        if other_enc:
            param_groups.append({
                'params': other_enc,
                'lr': scaled * (DECAY ** 2),   # same as earliest blocks
                'weight_decay': 0.05,
                'name': 'encoder_embed'
            })
    else:
        # Fallback flat LR for encoder
        param_groups.append({
            'params': list(encoder.parameters()),
            'lr': scaled, 'weight_decay': 0.05, 'name': 'encoder_flat'
        })

    if getattr(classifier.z_bridge, 'pos_mode', 'sincos') == 'timm':
        # timm-initialised bridge + CLS token: scale-relative LRs, i.e. each tensor moves by the same
        # relative amount per step as the top encoder block at `scaled` (see scale_relative_param_groups).
        # A flat 5x LR rewrote the tiny level-0/1 weights every step and fine-tuning stayed at chance.
        ref_rms = blocks[-1][0].to_qkv.weight.detach().float().pow(2).mean().sqrt().item() if blocks else 0.02
        param_groups += scale_relative_param_groups(classifier.z_bridge.named_parameters(), scaled, ref_rms,
                                                    weight_decay=0.05, prefix='z_bridge.')
        if getattr(classifier, 'readout', 'pooler') == 'cls':
            param_groups += scale_relative_param_groups([('cls_token', classifier.cls_token)], scaled, ref_rms)
    else:
        # Randomly initialised bridge: ~5x backbone LR — needs to adapt fast
        param_groups.append({
            'params': list(classifier.z_bridge.parameters()),
            'lr': scaled * 5.0, 'weight_decay': 0.05, 'name': 'z_bridge'
        })
    # Pooler and classification head: 100x backbone LR — randomly initialised
    param_groups.append({
        'params': list(classifier.pooler.parameters()),
        'lr': scaled * 100.0, 'weight_decay': 1e-4, 'name': 'pooler'
    })
    param_groups.append({
        'params': list(classifier.head.parameters()),
        'lr': scaled * 100.0, 'weight_decay': 1e-4, 'name': 'head'
    })

    return torch.optim.AdamW(param_groups)


def _mixup_batch(imgs, labels, alpha=0.2, num_classes=200):
    """
    Mixup augmentation — mixes pairs of images and produces soft labels.
    Returns: mixed_imgs, labels_a, labels_b, lam
    WHY Mixup on CUB-200:
      Only 5994 training images across 200 classes (~30/class). Mixup creates
      interpolated training samples and soft targets, acting as a powerful
      regularizer that significantly reduces overfitting on small datasets.
    """
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    B   = imgs.shape[0]
    perm = torch.randperm(B, device=imgs.device)
    mixed = lam * imgs + (1.0 - lam) * imgs[perm]
    return mixed, labels, labels[perm], lam


def stratified_val_split(labels, frac, seed=1234):
    """Per-class random split of indices (fixed seed). Returns (train_idx, val_idx).
    Same procedure as analysis/select_epoch_val.py."""
    g = torch.Generator().manual_seed(seed)
    val = []
    for c in labels.unique():
        idx = (labels == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        val.append(idx[:max(1, round(len(idx) * frac))])
    val = torch.cat(val)
    mask = torch.ones(len(labels), dtype=torch.bool)
    mask[val] = False
    return mask.nonzero().flatten(), val


@torch.no_grad()
def _predict(classifier, loader, views="single", amp_dtype=torch.bfloat16):
    """
    Accuracy / macro-F1 of `classifier` on `loader`.
      views='single' : one forward per image (used for per-epoch validation)
      views='tta10'  : original + flip × (full image + 4 corner crops at 90%, resized back),
                       logits averaged over 10 views (final test report only)
    """
    classifier.eval()
    all_preds, all_tgts = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast('cuda', dtype=amp_dtype):
            logits = classifier(imgs)
            if views == "tta10":
                B, C, H, W = imgs.shape
                s = int(H * 0.90)
                logits = logits + classifier(torch.flip(imgs, dims=[-1]))
                for r, c in [(0, 0), (0, W - s), (H - s, 0), (H - s, W - s)]:
                    crop = F.interpolate(imgs[:, :, r:r + s, c:c + s], size=(H, W),
                                         mode='bilinear', align_corners=False)
                    logits = logits + classifier(crop) + classifier(torch.flip(crop, dims=[-1]))
                logits = logits / 10.0
        all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
        all_tgts.extend(labels.numpy())
    acc = accuracy_score(all_tgts, all_preds)
    _, _, f1, _ = precision_recall_fscore_support(all_tgts, all_preds, average='macro', zero_division=0)
    return acc, f1


def run_finetuning(jepa_model, train_loader, val_loader, test_loader, num_classes=200,
                   epochs=80, ft_lr_scale=1.0, warmup_epochs=10, patience=0, final_tta=False,
                   teacher=None, distill_alpha=0.5, distill_temp=2.0):
    """
    End-to-end supervised fine-tuning: LLRD + Mixup, cosine schedule with linear warmup.

    V7 protocol fix: the best epoch is chosen on a VALIDATION split carved from the
    train set (single view, every epoch). The test set is evaluated exactly once, on the
    best-validation checkpoint, reported both single-view and with 10-view TTA.
    Previously the best epoch was chosen by 10-view TEST accuracy every epoch, which
    inflates the reported number (test-set selection).
    """
    print("\n" + "=" * 70)
    print("      PHASE 2B: END-TO-END SUPERVISED FINE-TUNING (CUB-200)")
    print("=" * 70)
    print("Optimizer : LLRD (layer-wise LR decay, factor=0.75 per block group)")
    print("Augment   : Safe curated (Rotate +-15 deg, Translate, mild ColorJitter) + Mixup alpha=0.2")
    print(f"Selection : best single-view accuracy on {len(val_loader.dataset)} validation images (from train)")
    print("Test      : evaluated once at the end - single view and 10-view TTA")
    print(f"Scheduler : {warmup_epochs}-epoch linear warmup -> cosine decay ({epochs} epochs total)")
    print(f"LR scale  : {ft_lr_scale:.2f}x  (base backbone lr = {1e-5 * ft_lr_scale:.2e})\n")

    classifier = QuadtreeClassifier(jepa_model, num_classes=num_classes).to(device)
    optimizer = _build_llrd_optimizer(classifier, base_lr=1e-5, lr_scale=ft_lr_scale)
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_epochs=warmup_epochs,
                                            total_epochs=epochs, min_lr_ratio=1e-2)
    # label smoothing 0.05: 200 hard classes with ~30 images each
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler    = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))
    best_path = os.path.join(CHECKPOINT_DIR, "cub_finetuned_best.pt")

    best_val, best_epoch = -1.0, 0
    for epoch in range(1, epochs + 1):
        classifier.train()
        running_loss = 0.0
        start_t = time.time()

        for imgs, labels in train_loader:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            imgs, labels_a, labels_b, lam = _mixup_batch(imgs, labels, alpha=0.2,
                                                          num_classes=num_classes)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=amp_dtype):
                logits = classifier(imgs)
                loss = lam * criterion(logits, labels_a) + (1.0 - lam) * criterion(logits, labels_b)
                if teacher is not None:
                    # knowledge distillation (Hinton et al.): match the teacher's softened predictions
                    with torch.no_grad():
                        t_logits = teacher(imgs).float()
                    T = distill_temp
                    kd = F.kl_div(F.log_softmax(logits.float() / T, dim=1), F.softmax(t_logits / T, dim=1),
                                  reduction='batchmean') * T * T
                    loss = (1.0 - distill_alpha) * loss + distill_alpha * kd

            if amp_dtype == torch.float16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
                optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        elapsed = time.time() - start_t
        val_acc, val_f1 = _predict(classifier, val_loader, "single", amp_dtype)
        improved = val_acc > best_val
        if improved:
            best_val, best_epoch = val_acc, epoch
            torch.save(classifier.state_dict(), best_path)
        print(f"FT Epoch [{epoch:02d}/{epochs:02d}]  Loss: {running_loss/len(train_loader):.4f}  "
              f"Val Acc: {val_acc*100:.2f}%  Val F1: {val_f1*100:.2f}%  "
              f"LR: {scheduler.get_last_lr()[0]:.2e}  Time: {elapsed:.1f}s{'  *best*' if improved else ''}",
              flush=True)
        # Early stopping: stop once validation has not improved for `patience` epochs (0 = off)
        if patience and epoch - best_epoch >= patience:
            print(f"Early stop: no validation improvement for {patience} epochs (best epoch {best_epoch})", flush=True)
            break

    # Test exactly once, on the best-validation checkpoint
    classifier.load_state_dict(torch.load(best_path, map_location=device))
    test_acc, test_f1 = _predict(classifier, test_loader, "single", amp_dtype)
    tta_acc = tta_f1 = None
    if final_tta:   # 10 forward passes per image (~10x the cost of the single-view test)
        tta_acc, tta_f1 = _predict(classifier, test_loader, "tta10", amp_dtype)
    print("\n" + "=" * 62)
    print(f"  [[OK]] CUB-200 FINE-TUNING (best val epoch {best_epoch}, val acc {best_val*100:.2f}%)")
    print(f"  Test top-1 (single view): {test_acc*100:.2f}%   macro-F1 {test_f1*100:.2f}%")
    if tta_acc is not None:
        print(f"  Test top-1 (10-view TTA): {tta_acc*100:.2f}%   macro-F1 {tta_f1*100:.2f}%")
    print("=" * 62)
    return {"best_epoch": best_epoch, "val_acc": best_val, "test_acc": test_acc, "test_acc_tta": tta_acc}


def build_model(a, verbose=True):
    """
    Backbone + tokenizer + bridge from an argparse-style namespace `a` (also used to build a
    distillation teacher with its own settings). Fields: pretrained_model, no_pretrained,
    match_norm_eps, dropout, drop_path, tokenizer, token_budget, scorer, min_patch,
    quadtree_min_patch, embed_mode, prop_attn, bridge_init, random_split_only.
    """
    log = print if verbose else (lambda *x, **k: None)
    # Architecture options the pretrained checkpoint needs (DINOv2: LayerScale). The default
    # backbone gets no LayerScale either way; its LayerNorm eps is only changed with
    # --match_norm_eps so earlier checkpoints evaluate identically.
    backbone_kwargs = {}
    if not a.no_pretrained:
        tk = vit_kwargs_from_timm(a.pretrained_model)
        backbone_kwargs["layer_scale_init"] = tk["layer_scale_init"]
        if a.match_norm_eps:
            backbone_kwargs["norm_eps"] = tk["norm_eps"]
        log(f"Backbone: {a.pretrained_model} | LayerScale: {tk['layer_scale_init'] is not None} | "
            f"norm eps: {backbone_kwargs.get('norm_eps', 1e-5)}")
    base_vit = ViT(dim=768, depth=12, heads=12, mlp_dim=3072, dim_head=64,
                   dropout=a.dropout,            # 0.0 for fine-tuning pretrained ViTs (see --dropout)
                   drop_path_rate=a.drop_path,   # stochastic depth
                   qkv_bias=True, **backbone_kwargs).to(device)
    if not a.no_pretrained:
        load_pretrained_vit_weights(base_vit, model_name=a.pretrained_model)

    merge = a.embed_mode == "merge"
    tok_kwargs = None
    if a.tokenizer == "greedy":
        tok_kwargs = dict(scorer=a.scorer, min_patch=a.min_patch)
        if a.scorer == "attention":
            tok_kwargs.update(glimpse_model=a.glimpse_model, glimpse_size=a.glimpse_size)
    elif a.tokenizer == "quadtree" and a.quadtree_min_patch != 8:
        tok_kwargs = dict(min_patch=a.quadtree_min_patch)
    elif a.tokenizer == "uniform" and a.token_budget != 256:
        grid = int(round(a.token_budget ** 0.5))
        if grid * grid != a.token_budget:
            raise ValueError(f"--tokenizer uniform needs a square --token_budget (64, 100, 121, 169, 196, 256), got {a.token_budget}")
        # fold: resize to 32*grid px, 32px patches. merge: patches keep ~original resolution.
        tok_kwargs = dict(grid=grid, native_side=merge)
    jepa_model = QuadtreeJEPA(base_vit=base_vit, embed_dim=768, target_budget=256,
                              tokenizer=a.tokenizer, tokenizer_kwargs=tok_kwargs).to(device)
    if a.tokenizer == "greedy":
        if a.token_budget != 256:
            jepa_model.tokenizer.budget = a.token_budget
        log(f"Greedy tokenizer: scorer={a.scorer} budget={a.token_budget} min_patch={a.min_patch}px"
            + (f" | glimpse {a.glimpse_model} @ {a.glimpse_size}px" if a.scorer == "attention" else ""))
    jepa_model.random_split_only = a.random_split_only
    jepa_model.prop_attn = a.prop_attn
    n_tok = a.token_budget if a.tokenizer in ("greedy", "uniform") else 256
    log(f"Tokenizer: {a.tokenizer} ({n_tok} tokens) | Masking: "
        f"{'random split only' if (a.random_split_only or a.tokenizer == 'uniform') else 'cross-scale + random'}"
        + (f" | quadtree min patch {a.quadtree_min_patch}px" if a.tokenizer == "quadtree" else ""))
    if a.bridge_init == "timm":
        jepa_model.init_bridge_from_timm(a.pretrained_model, image_size=504, embed_mode=a.embed_mode)
        log(f"Bridge: initialised from {a.pretrained_model} | embed mode: {a.embed_mode} | "
            f"proportional attention: {a.prop_attn}")
    return jepa_model


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    try:
        # errors='replace': a non-ASCII character can't crash a run on a cp1252 Windows console
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="QuadTree-JEPA V3 CUB-200 Training & Evaluation")
    parser.add_argument("--pretrain_epochs",  type=int,   default=100)
    parser.add_argument("--warmup_epochs",    type=int,   default=10,
                        help="SSL linear LR warmup epochs (v7 used 10 of 30; use ~2-3 for a 10-12 epoch run).")
    parser.add_argument("--ckpt_every",       type=int,   default=5,
                        help="Save an SSL checkpoint every N epochs (each is ~870 MB).")
    parser.add_argument("--probe_epochs",     type=int,   default=50)
    parser.add_argument("--finetune_epochs",  type=int,   default=80,
                        help="Fine-tuning epochs. Default 80 (up from 50) for better cosine tail convergence.")
    parser.add_argument("--val_frac",         type=float, default=0.1,
                        help="Fraction of the CUB train set held out (stratified, fixed seed) to choose the "
                             "fine-tuning epoch. The test set is evaluated once, at the end.")
    parser.add_argument("--dropout",          type=float, default=0.1,
                        help="ViT attention/MLP dropout. Use 0.0 when fine-tuning pretrained backbones: with 0.1 a frozen DINOv2 + linear CLS head reached 5%% train accuracy in 150 steps vs 100%% with 0.0 (2026-10-15).")
    parser.add_argument("--drop_path",        type=float, default=0.1,
                        help="ViT stochastic depth (max rate, linear schedule over depth).")
    parser.add_argument("--patience",         type=int,   default=0,
                        help="Fine-tuning early stopping: stop after N epochs without validation improvement (0 = off).")
    parser.add_argument("--final_tta",        action="store_true",
                        help="Also report 10-view TTA test accuracy at the end (~10x the single-view test cost).")
    parser.add_argument("--skip_probe",       action="store_true",
                        help="Skip the frozen-probe stage (feature extraction + probe), e.g. for fine-tuning-only runs.")
    parser.add_argument("--ft_warmup_epochs", type=int,   default=10,
                        help="Linear LR warmup epochs for fine-tuning.")
    parser.add_argument("--ft_lr_scale",      type=float, default=1.0,
                        help="Scale factor on all LLRD learning rates. 1.0=default, 2.0=more aggressive.")
    parser.add_argument("--batch_size",       type=int,   default=20,
                        help="Images per GPU batch. Empirically validated: "
                             "batch=20 stays safely within 3.2 GB VRAM, preventing Windows 11 "
                             "from paging tensors to system RAM over PCIe (which caused the 32x slowdown at batch=40).")
    parser.add_argument("--accum_steps",      type=int,   default=1,
                        help="Gradient accumulation steps. accum=1 at batch=20 gives "
                             "effective batch=20; set accum=2 for effective batch=40.")
    parser.add_argument("--num_workers",      type=int,   default=2,
                        help="DataLoader workers. 2 is sufficient: GPU step takes ~1.5-2s, "
                             "giving workers plenty of time to prefetch next batch while keeping CPU cool (~65-72C).")
    parser.add_argument("--finetune",         action="store_true")
    parser.add_argument("--eval_only",        action="store_true")
    parser.add_argument("--skip_ssl_ckpt",    action="store_true",
                        help="Skip loading SSL checkpoint. Use ImageNet pretrained ViT weights only.")
    parser.add_argument("--resume",           nargs="?", const="latest", default=None,
                        help="Resume pre-training from checkpoint. Specify epoch number (e.g. --resume 5), "
                             "checkpoint path, or leave without value (--resume) to resume from latest.")
    parser.add_argument("--no_pretrained",    action="store_true",
                        help="Train ViT backbone completely from scratch instead of loading pre-trained ImageNet weights")
    parser.add_argument("--embed_mode",       choices=["fold", "merge"], default="fold",
                        help="timm bridge: fold = each patch resized to the pretrained patch size (default); "
                             "merge = patch cut into native-size sub-patches, each embedded with the unchanged "
                             "pretrained patch embedding, then averaged (token merge); positions averaged too.")
    parser.add_argument("--prop_attn",        action="store_true",
                        help="Proportional attention: log(token area in native patches) added to attention logits per key.")
    parser.add_argument("--quadtree_min_patch", type=int, choices=[8, 16], default=8,
                        help="Fixed-quota quadtree: 16 drops the 8px level (20/156/80 tokens of 64/32/16px).")
    parser.add_argument("--distill_from",     type=str, default=None,
                        help="Fine-tuning distillation: run folder of a fine-tuned teacher (its cub_finetuned_best.pt).")
    parser.add_argument("--distill_tokenizer", choices=["quadtree", "uniform", "greedy"], default="uniform")
    parser.add_argument("--distill_budget",   type=int,   default=256)
    parser.add_argument("--distill_embed_mode", choices=["fold", "merge"], default="fold")
    parser.add_argument("--distill_prop_attn", action="store_true")
    parser.add_argument("--distill_alpha",    type=float, default=0.5, help="Weight of the distillation (KL) term.")
    parser.add_argument("--distill_temp",     type=float, default=2.0, help="Distillation temperature.")
    parser.add_argument("--readout",          choices=["mean4", "cls", "cls+mean4"], default="mean4",
                        help="Frozen-probe features: mean of last-4 layers over patch tokens (default, used so far), "
                             "the pretrained CLS token's final output, or both concatenated (DINOv2-style).")
    parser.add_argument("--match_norm_eps",   action="store_true",
                        help="Use the pretrained model's LayerNorm eps (1e-6 for timm ViTs) instead of 1e-5. "
                             "Off by default so earlier checkpoints evaluate identically; use for new backbones.")
    parser.add_argument("--pretrained_model", type=str, default="vit_base_patch16_224",
                        help="timm model name for pre-trained ViT weights")
    parser.add_argument("--tokenizer",        choices=["quadtree", "uniform", "greedy"], default="quadtree",
                        help="quadtree: fixed per-level quotas (20/160/60/16). uniform: budget-matched control, "
                             "16x16 grid of 32px patches. greedy: Quadformer-style score-driven splitting "
                             "(adaptive_tokenizer.py) with --scorer / --token_budget / --min_patch.")
    parser.add_argument("--scorer",           choices=["variance", "pixelblur", "feature", "attention"], default="pixelblur",
                        help="greedy tokenizer only: which patches to split first.")
    parser.add_argument("--seed",             type=int, default=None,
                        help="Seed python/numpy/torch for a reproducible run (default: unseeded, as before).")
    parser.add_argument("--glimpse_model",    type=str, default="vit_base_patch14_reg4_dinov2.lvd142m",
                        help="--scorer attention: frozen ViT whose last-layer CLS attention decides where to split. "
                             "vit_small_patch14_reg4_dinov2.lvd142m is ~4x cheaper per token.")
    parser.add_argument("--glimpse_size",     type=int, default=224,
                        help="--scorer attention: glimpse input size in px (multiple of 14 for DINOv2): "
                             "112 = 64 tokens, 168 = 144, 224 = 256.")
    parser.add_argument("--token_budget",     type=int, default=256,
                        help="Tokens per image for greedy (64 + 3k) and uniform (a square) tokenizers: "
                             "64, 100, 121, 169, 196, 256 work for both. SSL training assumes 256.")
    parser.add_argument("--min_patch",        type=int, choices=[8, 16], default=16,
                        help="greedy tokenizer only: smallest patch side in px.")
    parser.add_argument("--random_split_only", action="store_true",
                        help="Ablation: disable cross-scale masking; use only the random 180/76 token split.")
    parser.add_argument("--bridge_init",      choices=["timm", "random"], default="timm",
                        help="timm: bridge initialised from the timm model's trained patch embedding + pos-embed "
                             "(frozen probe 56.8%% with no SSL). random: V6 random bridge (5.3%%).")
    parser.add_argument("--run_name",         type=str, default="v7",
                        help="Checkpoints, feature caches and fine-tune weights go to checkpoints/cub/<run_name>. "
                             "Keeps runs from resuming or loading each other's files.")
    args = parser.parse_args()

    if args.seed is not None:            # reproducible runs (python, numpy, torch incl. CUDA)
        import random as _random
        _random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        print(f"Seed: {args.seed}")

    global CHECKPOINT_DIR
    CHECKPOINT_DIR = os.path.join("./checkpoints/cub", args.run_name)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    print(f"Run folder: {CHECKPOINT_DIR}")

    # -- Datasets --
    # SSL pre-training: strong DINO-style augmentation (RandomResizedCrop etc.)
    ssl_dataset  = CUB200Dataset(DATA_DIR, is_train=True,  ssl_mode=True)
    # Fine-tuning: TrivialAugmentWide
    ft_dataset   = CUB200Dataset(DATA_DIR, is_train=True,  ssl_mode=False)
    test_dataset = CUB200Dataset(DATA_DIR, is_train=False, ssl_mode=False)

    print(f"CUB-200 | Train: {len(ssl_dataset)} | Test: {len(test_dataset)} | "
          f"Classes: 200")

    loader_kwargs = dict(
        batch_size         = args.batch_size,
        num_workers        = args.num_workers,
        pin_memory         = True,
        persistent_workers = (args.num_workers > 0),
        prefetch_factor    = 2 if args.num_workers > 0 else None,
    )

    ssl_loader  = DataLoader(ssl_dataset,  shuffle=True,  **loader_kwargs)
    ft_loader   = DataLoader(ft_dataset,   shuffle=True,  **loader_kwargs)
    # Evaluation loaders: at most 2 workers, NOT persistent, so their processes exit after each pass.
    # On Windows every worker re-imports torch (~0.7 GB each); persistent train + val + test workers
    # (12 processes) exhausted RAM / the page file (error 1455) on a 16 GB machine (2026-10-16).
    eval_kwargs = dict(batch_size=args.batch_size, num_workers=min(2, args.num_workers), pin_memory=True,
                       persistent_workers=False)
    test_loader = DataLoader(test_dataset, shuffle=False, **eval_kwargs)

    # -- V5 Model: ViT-Base Backbone (depth=12, heads=12, dim=768, mlp=3072) --
    # GPU: RTX 4060 Laptop (SM89, Ada Lovelace, 8 GB VRAM)
    # VRAM budget: batch=20 uses ~3.2 GB -> safe on 8 GB
    amp_dtype_name = 'BF16' if torch.cuda.is_bf16_supported() else 'FP16'
    print(f"GPU Optimizations: TF32={torch.backends.cuda.matmul.allow_tf32} | "
          f"cuDNN.benchmark={torch.backends.cudnn.benchmark} | "
          f"AMP={amp_dtype_name} | batch={args.batch_size} | workers={args.num_workers}")
    jepa_model = build_model(args)
    n_params = sum(p.numel() for p in jepa_model.parameters() if p.requires_grad) / 1e6
    print(f"Model: QuadTree-JEPA V7 | Params: {n_params:.1f}M | "
          f"ViT depth=12, heads=12, mlp=3072 | Pretrained: {not args.no_pretrained}")

    if not args.eval_only:
        if not args.resume:
            # Invalidate stale feature caches if starting a brand new run
            for old in ["cub_train_feats.pt", "cub_test_feats.pt", "jepa_cub_latest.pt"]:
                p = os.path.join(CHECKPOINT_DIR, old)
                if os.path.exists(p):
                    os.remove(p)
                    print(f"  Removed stale cache: {p}")

        jepa_model = run_pretraining(
            jepa_model, ssl_loader,
            epochs=args.pretrain_epochs,
            accum_steps=args.accum_steps,
            resume=args.resume,
            is_pretrained=(not args.no_pretrained),
            bridge_lr=(2e-5 if args.bridge_init == "timm" else None),
            warmup_epochs=args.warmup_epochs, ckpt_every=args.ckpt_every
        )
    else:
        if not args.skip_ssl_ckpt:
            latest = os.path.join(CHECKPOINT_DIR, "jepa_cub_latest.pt")
            if os.path.exists(latest):
                print(f"Loading checkpoint: {latest}")
                sd = torch.load(latest, map_location=device, weights_only=False)
                if 'model_state_dict' in sd:
                    sd = sd['model_state_dict']
                jepa_model.load_state_dict(sd, strict=False)
        else:
            print("--skip_ssl_ckpt: Using ImageNet pretrained ViT weights only.")
            for old in ["cub_train_feats.pt", "cub_test_feats.pt"]:
                p = os.path.join(CHECKPOINT_DIR, old)
                if os.path.exists(p):
                    os.remove(p)
                    print(f"  Removed stale cache: {p}")

    # -- Phase 2A: Frozen Linear Probe --
    # V4 BUG FIX: previously used is_train=True (ssl_mode=False) which applied
    # TrivialAugmentWide -> every call to extract_cub_features produced different
    # random features for the same images -> linear probe accuracy varied +/-2-3%.
    # force_eval_transform=True overrides to deterministic resize+normalize only.
    #
    # V5-06 FIX: When --skip_ssl_ckpt is used, ZAxisFusionBridge is randomly
    # initialized (it's the custom patch embedding — it maps pixel patches to
    # 768-dim tokens). Feeding ImageNet ViT transformer blocks randomly-projected
    # input produces garbage features (~5% probe accuracy).
    # Fix: use the timm model's own trained patch embedding + ViT for the probe.
    # Fine-tuning still goes through the full QuadTree path at 504px.
    if args.skip_probe:
        print("--skip_probe: skipping frozen-probe feature extraction and probe")
    else:
        eval_train_loader = DataLoader(
            CUB200Dataset(DATA_DIR, is_train=True, force_eval_transform=True),
            batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True
        )
        # timm baseline features get their own filenames so they can never be read back as JEPA features
        feat_prefix = "timm" if args.skip_ssl_ckpt else "cub"
        if not args.skip_ssl_ckpt and args.readout != "mean4":
            feat_prefix = f"cub_{args.readout.replace('+', '_')}"     # separate cache per readout
        train_cache = os.path.join(CHECKPOINT_DIR, f"{feat_prefix}_train_feats.pt")
        test_cache  = os.path.join(CHECKPOINT_DIR, f"{feat_prefix}_test_feats.pt")

        if args.skip_ssl_ckpt:
            # Use timm directly for probe: its patch embed + ViT both trained on ImageNet
            train_feats, train_labels = extract_timm_features(
                args.pretrained_model, eval_train_loader, train_cache)
            test_feats,  test_labels  = extract_timm_features(
                args.pretrained_model, test_loader,       test_cache)
        else:
            train_feats, train_labels = extract_cub_features(jepa_model, eval_train_loader, train_cache, args.readout)
            test_feats,  test_labels  = extract_cub_features(jepa_model, test_loader,       test_cache, args.readout)

        evaluate_frozen_probe(
            train_feats, train_labels,
            test_feats,  test_labels,
            num_classes=200, epochs=args.probe_epochs
        )

    # -- Phase 2B: End-to-End Supervised Fine-Tuning --
    if args.finetune:
        # Stratified train/validation split of the CUB train set (fixed seed): fine-tune on the
        # train part with augmentation, choose the epoch on the validation part (eval transform).
        labels_all = torch.tensor([lbl for _, lbl in ft_dataset.samples])
        tr_idx, va_idx = stratified_val_split(labels_all, args.val_frac)
        print(f"Fine-tune split: {len(tr_idx)} train / {len(va_idx)} validation images (val_frac={args.val_frac})")
        eval_view = CUB200Dataset(DATA_DIR, is_train=True, force_eval_transform=True)
        # persistent workers: on Windows, loader worker processes are otherwise re-spawned every epoch
        ft_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True,
                         persistent_workers=args.num_workers > 0)
        ft_train_loader = DataLoader(torch.utils.data.Subset(ft_dataset, tr_idx.tolist()), shuffle=True, **ft_kwargs)
        ft_val_loader   = DataLoader(torch.utils.data.Subset(eval_view, va_idx.tolist()), shuffle=False, **eval_kwargs)
        teacher = None
        if args.distill_from:
            import copy as _copy
            t_args = _copy.copy(args)
            t_args.tokenizer, t_args.token_budget = args.distill_tokenizer, args.distill_budget
            t_args.embed_mode, t_args.prop_attn = args.distill_embed_mode, args.distill_prop_attn
            t_args.quadtree_min_patch = 8
            teacher = QuadtreeClassifier(build_model(t_args, verbose=False), num_classes=200).to(device)
            t_path = os.path.join("checkpoints", "cub", args.distill_from, "cub_finetuned_best.pt")
            teacher.load_state_dict(torch.load(t_path, map_location=device))      # strict
            teacher.eval()
            for p_ in teacher.parameters():
                p_.requires_grad = False
            print(f"Distillation: teacher {t_path} ({args.distill_tokenizer}, {args.distill_budget} tokens, "
                  f"{args.distill_embed_mode}) | alpha {args.distill_alpha} | T {args.distill_temp}")
        run_finetuning(
            jepa_model, ft_train_loader, ft_val_loader, test_loader,
            num_classes=200, epochs=args.finetune_epochs,
            ft_lr_scale=args.ft_lr_scale, warmup_epochs=args.ft_warmup_epochs,
            patience=args.patience, final_tta=args.final_tta,
            teacher=teacher, distill_alpha=args.distill_alpha, distill_temp=args.distill_temp
        )


if __name__ == "__main__":
    main()
