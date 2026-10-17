import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import numpy as np

# ============================================================================
#  V3 QuadTree-JEPA — Fully Vectorized, Zero CPU-Sync, Batch-Safe
#  Changes vs V2:
#   - QuadtreeTokenizer: returns (dict of level tensors, (256,3) position tensor)
#     → eliminates 512 .item() PCIe sync stalls per image
#   - ZAxisFusionBridge: pure tensor forward, zero Python loops
#   - ScaleAwareAttentivePool: activated level_bias embeddings (was dead code)
#   - PredictorBlock: Dropout(0.1) added to MLP (SSL regularization)
#   - QuadtreeJEPA: precomputed level_ids buffer; batched extract_features_batch()
#   - QuadtreeClassifier: fully fixed batch forward for any B≥1
# ============================================================================


class QuadtreeTokenizer(nn.Module):
    """
    V3 Fully Vectorized QuadTree Tokenizer.
    Zero Python loops inside forward(), zero .item() calls, zero PCIe stalls.

    Fixed token budget breakdown (always deterministic for 512×512 padded input):
      Level 0 (64×64): split 44 → keep 20 tokens
      Level 1 (32×32): from 44*4=176, split 16 → keep 160 tokens
      Level 2 (16×16): from 16*4=64,  split  4 → keep  60 tokens
      Level 3 ( 8× 8): from  4*4=16,  keep all 16 tokens
      Total: 20 + 160 + 60 + 16 = 256 tokens  ✓
    """
    # Budget constants
    N_SPLIT_L0 = 44;  N_KEEP_L0 = 20    # 64 - 44 = 20
    N_L1_TOTAL = 176; N_SPLIT_L1 = 16;  N_KEEP_L1 = 160  # 176 - 16 = 160
    N_L2_TOTAL = 64;  N_SPLIT_L2 = 4;   N_KEEP_L2 = 60   # 64 - 4  = 60
    N_L3_TOTAL = 16

    def __init__(self, target_budget=256, max_level=3, min_relative_contrast=0.3, min_patch=8):
        """min_patch=16 drops the 8px level: with a 14/16px patch embedding an 8px token adds a token but
        no pixel information. Its 16 tokens are re-allocated to 16px patches: L1 splits 16 -> 20, no L2
        splits, giving 20 (64px) + 156 (32px) + 80 (16px) = 256 tokens. Default 8 = original quotas."""
        super().__init__()
        self.target_budget = target_budget
        self.max_level = max_level
        self.min_relative_contrast = min_relative_contrast
        if min_patch == 16:
            self.N_SPLIT_L1, self.N_SPLIT_L2 = 20, 0
        elif min_patch != 8:
            raise ValueError("QuadtreeTokenizer min_patch must be 8 or 16")

    def forward(self, image):
        """
        Args:
            image: (C, H, W) or (1, C, H, W) GPU tensor

        Returns:
            patches_by_level (dict):
                {0: (20,  3*64*64), 1: (160, 3*32*32),
                 2: (60,  3*16*16), 3: (16,  3*8*8)}   — all on GPU
            positions (Tensor): (256, 3) float32  [X, Y, Z_level]
              — no .item() calls, no PCIe stalls
        """
        if image.dim() == 4:
            image = image.squeeze(0)
        device = image.device
        C, H, W = image.shape

        # Pad to nearest multiple of 64
        pad_h = (64 - H % 64) % 64
        pad_w = (64 - W % 64) % 64
        if pad_h > 0 or pad_w > 0:
            image = F.pad(image, (0, pad_w, 0, pad_h))
        _, pH, pW = image.shape
        nH, nW = pH // 64, pW // 64    # e.g. 8×8 = 64 for 512×512

        # Luminance map (entirely on GPU)
        gray = 0.2989 * image[0] + 0.5870 * image[1] + 0.1140 * image[2]  # (pH, pW)

        # ── Level 0: nH*nW patches (64×64) ───────────────────────────────────
        patches_L0 = (image.unfold(1, 64, 64).unfold(2, 64, 64)        # (C, nH, nW, 64, 64)
                           .permute(1, 2, 0, 3, 4)
                           .reshape(nH * nW, C, 64, 64))                # (N0, C, 64, 64)

        gray_L0 = gray.unfold(0, 64, 64).unfold(1, 64, 64).reshape(nH * nW, 64, 64)
        var_L0  = gray_L0.var(dim=[1, 2])                               # (N0,)

        # Grid coords — pure tensors, zero .item()
        col_idx = torch.arange(nH * nW, device=device) % nW
        row_idx = torch.arange(nH * nW, device=device) // nW
        xs_L0 = col_idx.float() * 64   # (N0,)
        ys_L0 = row_idx.float() * 64   # (N0,)

        n_split_L0 = min(self.N_SPLIT_L0, nH * nW - 4)   # guard for small images
        n_keep_L0  = nH * nW - n_split_L0

        _, split_0_idx = torch.topk(var_L0, k=n_split_L0)
        keep_0_mask = torch.ones(nH * nW, dtype=torch.bool, device=device)
        keep_0_mask[split_0_idx] = False

        kept_L0  = patches_L0[keep_0_mask].reshape(n_keep_L0, -1)     # (20, 3*64*64)
        pos_L0   = torch.stack([xs_L0[keep_0_mask],
                                 ys_L0[keep_0_mask],
                                 torch.zeros(n_keep_L0, device=device)], dim=1)  # (20, 3)

        # ── Level 1: n_split_L0*4 patches (32×32) ────────────────────────────
        split_L0   = patches_L0[split_0_idx]          # (44, C, 64, 64)
        xs_sp0     = xs_L0[split_0_idx]               # (44,)
        ys_sp0     = ys_L0[split_0_idx]               # (44,)

        patches_L1 = (split_L0.unfold(2, 32, 32).unfold(3, 32, 32)    # (44, C, 2, 2, 32, 32)
                              .permute(0, 2, 3, 1, 4, 5)
                              .reshape(n_split_L0 * 4, C, 32, 32))     # (176, C, 32, 32)

        gray_L1 = (0.2989 * patches_L1[:, 0] +
                   0.5870 * patches_L1[:, 1] +
                   0.1140 * patches_L1[:, 2])
        var_L1  = gray_L1.var(dim=[1, 2])                              # (176,)

        dx_L1 = torch.tensor([0., 32.,  0., 32.], device=device).repeat(n_split_L0)
        dy_L1 = torch.tensor([0.,  0., 32., 32.], device=device).repeat(n_split_L0)
        xs_L1 = xs_sp0.repeat_interleave(4) + dx_L1                   # (176,)
        ys_L1 = ys_sp0.repeat_interleave(4) + dy_L1

        n_l1_total = n_split_L0 * 4
        n_split_L1 = min(self.N_SPLIT_L1, n_l1_total - 4)
        n_keep_L1  = n_l1_total - n_split_L1

        _, split_1_idx = torch.topk(var_L1, k=n_split_L1)
        keep_1_mask = torch.ones(n_l1_total, dtype=torch.bool, device=device)
        keep_1_mask[split_1_idx] = False

        kept_L1 = patches_L1[keep_1_mask].reshape(n_keep_L1, -1)      # (160, 3*32*32)
        pos_L1  = torch.stack([xs_L1[keep_1_mask],
                                ys_L1[keep_1_mask],
                                torch.ones(n_keep_L1, device=device)], dim=1)  # (160, 3)

        # ── Level 2: n_split_L1*4 patches (16×16) ────────────────────────────
        split_L1   = patches_L1[split_1_idx]          # (16, C, 32, 32)
        xs_sp1     = xs_L1[split_1_idx]
        ys_sp1     = ys_L1[split_1_idx]

        patches_L2 = (split_L1.unfold(2, 16, 16).unfold(3, 16, 16)    # (16, C, 2, 2, 16, 16)
                              .permute(0, 2, 3, 1, 4, 5)
                              .reshape(n_split_L1 * 4, C, 16, 16))     # (64, C, 16, 16)

        gray_L2 = (0.2989 * patches_L2[:, 0] +
                   0.5870 * patches_L2[:, 1] +
                   0.1140 * patches_L2[:, 2])
        var_L2  = gray_L2.var(dim=[1, 2])                              # (64,)

        dx_L2 = torch.tensor([0., 16.,  0., 16.], device=device).repeat(n_split_L1)
        dy_L2 = torch.tensor([0.,  0., 16., 16.], device=device).repeat(n_split_L1)
        xs_L2 = xs_sp1.repeat_interleave(4) + dx_L2
        ys_L2 = ys_sp1.repeat_interleave(4) + dy_L2

        n_l2_total = n_split_L1 * 4
        n_split_L2 = min(self.N_SPLIT_L2, n_l2_total - 1)
        n_keep_L2  = n_l2_total - n_split_L2

        _, split_2_idx = torch.topk(var_L2, k=n_split_L2)
        keep_2_mask = torch.ones(n_l2_total, dtype=torch.bool, device=device)
        keep_2_mask[split_2_idx] = False

        kept_L2 = patches_L2[keep_2_mask].reshape(n_keep_L2, -1)      # (60, 3*16*16)
        pos_L2  = torch.stack([xs_L2[keep_2_mask],
                                ys_L2[keep_2_mask],
                                torch.full((n_keep_L2,), 2., device=device)], dim=1)  # (60, 3)

        # ── Level 3: n_split_L2*4 patches (8×8) — all kept ───────────────────
        split_L2   = patches_L2[split_2_idx]          # (4, C, 16, 16)
        xs_sp2     = xs_L2[split_2_idx]
        ys_sp2     = ys_L2[split_2_idx]

        patches_L3 = (split_L2.unfold(2, 8, 8).unfold(3, 8, 8)        # (4, C, 2, 2, 8, 8)
                              .permute(0, 2, 3, 1, 4, 5)
                              .reshape(n_split_L2 * 4, C, 8, 8))       # (16, C, 8, 8)

        dx_L3 = torch.tensor([0., 8.,  0., 8.], device=device).repeat(n_split_L2)
        dy_L3 = torch.tensor([0., 0.,  8., 8.], device=device).repeat(n_split_L2)
        xs_L3 = xs_sp2.repeat_interleave(4) + dx_L3
        ys_L3 = ys_sp2.repeat_interleave(4) + dy_L3

        n_l3 = n_split_L2 * 4
        kept_L3 = patches_L3.reshape(n_l3, C * 8 * 8)   # explicit dims: n_l3 may be 0                         # (16, 3*8*8)
        pos_L3  = torch.stack([xs_L3,
                                ys_L3,
                                torch.full((n_l3,), 3., device=device)], dim=1)  # (16, 3)

        # ── Assemble — zero .item(), zero Python loops ────────────────────────
        patches_by_level = {
            0: kept_L0,   # (20,  12288)
            1: kept_L1,   # (160,  3072)
            2: kept_L2,   # (60,    768)
            3: kept_L3,   # (16,    192)
        }
        positions = torch.cat([pos_L0, pos_L1, pos_L2, pos_L3], dim=0)  # (256, 3)
        side = 64.0 / (2.0 ** positions[:, 2])                          # true side in px
        positions = torch.cat([positions, side.unsqueeze(1)], dim=1)    # (256, 4) [x, y, level, side]

        return patches_by_level, positions


class UniformTokenizer(nn.Module):
    """
    Budget-matched control for the quadtree: a uniform grid of 32×32 patches.
    A 504px image pads to 512 → 16×16 = 256 tokens, the same budget and pixel coverage
    as QuadtreeTokenizer, all at level 1. Same output format, so the bridge, encoder and
    feature extraction are shared unchanged.
    """
    LEVEL = 1
    PATCH = 32

    def __init__(self, grid=None, native_side=False):
        """grid=None: pad to a multiple of 32 and tile (16x16 = 256 tokens at 504px — original behaviour).
        grid=n: exactly n*n tokens, a uniform grid of patches ~H/n px of the original image.
          native_side=False: resize the image to 32n px and cut 32px patches (patch content downscaled).
          native_side=True:  resize to n*round(H/n) px and cut round(H/n)-px patches, i.e. patches keep
                             ~original resolution (needed by the 'merge' bridge, which embeds them at
                             native patch scale). Patch tensors are then not 32px, so only 'merge' accepts them.
        Positions: (N, 4) [x, y, level, side] — true top-left and side in original-image pixels."""
        super().__init__()
        self.grid, self.native_side = grid, native_side

    def forward(self, image):
        if image.dim() == 4:
            image = image.squeeze(0)
        C, H, W = image.shape
        s = self.PATCH
        if self.grid is None:
            image = F.pad(image, (0, (s - W % s) % s, 0, (s - H % s) % s))
            scale_x = scale_y = 1.0
        else:
            n = self.grid
            if self.native_side:
                s = max(1, round(H / n))                   # patch keeps ~original resolution
            image = F.interpolate(image.unsqueeze(0), size=(n * s, n * s), mode='bilinear',
                                  align_corners=False, antialias=True).squeeze(0)
            scale_x, scale_y = W / (n * s), H / (n * s)    # resized px -> original px
        nH, nW = image.shape[1] // s, image.shape[2] // s
        patches = (image.unfold(1, s, s).unfold(2, s, s)              # (C, nH, nW, s, s)
                        .permute(1, 2, 0, 3, 4).reshape(nH * nW, C * s * s))
        idx = torch.arange(nH * nW, device=image.device)
        col, row = (idx % nW).float(), (idx // nW).float()
        # true top-left and side in original-image pixels; the bridge samples position at x + side/2,
        # which is the true patch centre (identical to the previous centre-16 encoding for grid=n)
        xs, ys = col * s * scale_x, row * s * scale_y
        side = torch.full((nH * nW,), s * scale_x, device=image.device)
        positions = torch.stack([xs, ys, torch.full((nH * nW,), float(self.LEVEL), device=image.device), side], dim=1)
        empty = lambda d: image.new_zeros(0, C * d * d)
        patches_by_level = {0: empty(64), 1: patches, 2: empty(16), 3: empty(8)}
        return patches_by_level, positions

    def forward_batch(self, imgs):
        """Vectorised forward for a (B, C, H, W) batch -> BatchTokens (same tokens as forward per image)."""
        B, C, H, W = imgs.shape
        s = self.PATCH
        if self.grid is None:
            imgs = F.pad(imgs, (0, (s - W % s) % s, 0, (s - H % s) % s))
            scale_x = scale_y = 1.0
        else:
            n = self.grid
            if self.native_side:
                s = max(1, round(H / n))
            imgs = F.interpolate(imgs, size=(n * s, n * s), mode='bilinear', align_corners=False, antialias=True)
            scale_x, scale_y = W / (n * s), H / (n * s)
        nH, nW = imgs.shape[2] // s, imgs.shape[3] // s
        G = nH * nW
        patches = (imgs.unfold(2, s, s).unfold(3, s, s)               # (B, C, nH, nW, s, s)
                       .permute(0, 2, 3, 1, 4, 5).reshape(B * G, C * s * s))
        idx = torch.arange(G, device=imgs.device)
        col, row = (idx % nW).float(), (idx // nW).float()
        pos = torch.stack([col * s * scale_x, row * s * scale_y, torch.full((G,), float(self.LEVEL), device=imgs.device),
                           torch.full((G,), s * scale_x, device=imgs.device)], dim=1)
        return BatchTokens({self.LEVEL: patches}, {self.LEVEL: torch.arange(B * G, device=imgs.device)},
                           pos.unsqueeze(0).expand(B, -1, -1).contiguous())


class ZAxisFusionBridge(nn.Module):
    """
    V3 Z-Axis Fusion Bridge.
    Accepts structured tensor inputs from V3 tokenizer.
    4 grouped batched GEMMs + sinusoidal 2D + learnable 1D scale embeddings.
    Zero Python loops inside forward().
    """
    def __init__(self, embed_dim=768, pos_gain_init=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.projections = nn.ModuleDict({
            '0': nn.Linear(3 * 64 * 64, embed_dim),   # 12288 → 768
            '1': nn.Linear(3 * 32 * 32, embed_dim),   #  3072 → 768
            '2': nn.Linear(3 * 16 * 16, embed_dim),   #   768 → 768
            '3': nn.Linear(3 *  8 *  8, embed_dim),   #   192 → 768
        })
        # V6 input balance: with default N(0,1) scale embeddings and unit-gain sin-cos PE,
        # position (RMS ~1.2) drowned patch content (RMS ~0.7), so mean-pooled features
        # were ~95% identical across images before any training (analysis/diag_content_flow.py).
        # Content is LayerNormed to RMS 1; position enters through a learnable gain.
        self.content_norm = nn.LayerNorm(embed_dim)
        self.scale_embed = nn.Embedding(4, embed_dim)
        nn.init.trunc_normal_(self.scale_embed.weight, std=0.02)
        self.pos_gain = nn.Parameter(torch.tensor(float(pos_gain_init)))
        self.pos_mode = 'sincos'      # 'timm' after init_from_timm(): learnable 2D grid from timm
        self.image_size = None
        self.embed_mode = 'fold'      # 'merge' (init_from_timm): shared native patch embedding, averaged
        self.native_patch = None      # pretrained patch size in image px (14 DINOv2, 16 ViT-B/16)

        half_dim = embed_dim // 2
        omega = torch.exp(
            torch.arange(0, half_dim // 2, dtype=torch.float32)
            * -(np.log(10000.0) / (half_dim // 2))
        )
        self.register_buffer('omega', omega)

    def get_2d_pos_embed(self, xs, ys):
        """xs, ys: (N, 1). Returns (N, embed_dim) sinusoidal embedding."""
        omega = self.omega   # (D/4,)
        ex = xs * omega.unsqueeze(0)   # (N, D/4)
        ey = ys * omega.unsqueeze(0)
        ex = torch.cat([torch.sin(ex), torch.cos(ex)], dim=-1)   # (N, D/2)
        ey = torch.cat([torch.sin(ey), torch.cos(ey)], dim=-1)
        return torch.cat([ex, ey], dim=-1)                        # (N, D)

    def embed_content(self, patches_by_level):
        """Pixel content only: 4 grouped GEMMs (levels in position order) → LayerNorm. (N, D)"""
        proj_parts = [self.projections[str(z)](patches_by_level[z])
                      for z in range(4)
                      if z in patches_by_level and patches_by_level[z].shape[0] > 0]
        return self.content_norm(torch.cat(proj_parts, dim=0))

    def pos_embed(self, positions):
        """Position only: 2D embedding of the patch + scale embedding of Z, unscaled. (N, D)"""
        if self.pos_mode == 'timm':
            side = self._side(positions)
            if self.embed_mode == 'merge':
                pe_2d = self._merged_pos(positions[:, :2], side)
            else:
                # sample the (learnable) timm position grid at each patch centre
                centre = positions[:, :2] + side.unsqueeze(1) / 2                   # (N, 2) as (x, y)
                pe_2d = self._sample_pos(centre)
        else:
            pe_2d = self.get_2d_pos_embed(positions[:, 0:1], positions[:, 1:2])
        return pe_2d + self.scale_embed(positions[:, 2].long())

    @staticmethod
    def _side(positions):
        """True patch side in px: 4th position column when present, else implied by the level."""
        return positions[:, 3] if positions.shape[1] > 3 else 64.0 / (2.0 ** positions[:, 2])

    def _sample_pos(self, points):
        """Bilinear sample of the pos grid at (M, 2) image-px points (x, y) -> (M, D)."""
        grid = (points / self.image_size * 2 - 1).view(1, 1, -1, 2).to(self.pos_grid.dtype)
        pe = F.grid_sample(self.pos_grid, grid, mode='bilinear', align_corners=False)
        return pe.view(self.embed_dim, -1).T

    def _sub_count(self, side):
        """Native sub-patches per side: k = max(1, round(side / native_patch))."""
        return torch.clamp(torch.round(side / self.native_patch), min=1).long()

    def _merged_pos(self, topleft, side):
        """Merge mode: average of the pos embeddings at the k x k native sub-patch centres a patch
        covers (k from the true side), i.e. the position of the merged native tokens."""
        k_all = self._sub_count(side)
        out = topleft.new_zeros(topleft.shape[0], self.embed_dim, dtype=self.pos_grid.dtype)
        for k in k_all.unique().tolist():
            idx = (k_all == k).nonzero().flatten()
            off = (torch.arange(k, device=topleft.device, dtype=topleft.dtype) + 0.5) / k     # (k,)
            oy, ox = torch.meshgrid(off, off, indexing='ij')
            frac = torch.stack([ox.flatten(), oy.flatten()], dim=1)                           # (k*k, 2)
            pts = topleft[idx, None, :] + frac[None] * side[idx, None, None]                  # (n, k*k, 2)
            pe = self._sample_pos(pts.reshape(-1, 2)).view(len(idx), k * k, -1).mean(1)
            out[idx] = pe
        return out

    def _merged_content(self, patches_by_level):
        """Merge mode content: each s x s patch is resized to k*p (k = round(s/p)), cut into k x k native
        p x p sub-patches, embedded with the pretrained patch conv UNCHANGED, and averaged — a token
        merge of native tokens (cf. ToMe) rather than one token of a downscaled patch."""
        parts = []
        for z in range(4):
            P = patches_by_level.get(z)
            if P is None or P.shape[0] == 0:
                continue
            s = int(round((P.shape[1] / 3) ** 0.5))
            x = P.view(-1, 3, s, s) * self.norm_a + self.norm_b          # dataset -> pretrained normalisation
            k = max(1, round(s / self.native_patch)); t = k * int(self.native_patch)
            if t != s:
                x = F.interpolate(x, size=(t, t), mode='bilinear', align_corners=False, antialias=t < s)
            parts.append(self.native_conv(x.to(self.native_conv.weight.dtype)).mean(dim=(2, 3)))
        return torch.cat(parts, dim=0)

    def token_sizes(self, positions):
        """Area of each token in native patches, (side / native_patch)^2 — weights for proportional
        attention. Ones if the bridge has no pretrained patch size."""
        if self.native_patch is None:
            return torch.ones(positions.shape[0], device=positions.device)
        return (self._side(positions) / self.native_patch) ** 2

    @torch.no_grad()
    def init_from_timm(self, timm_model, image_size=504,
                       data_mean=(0.485, 0.456, 0.406), data_std=(0.229, 0.224, 0.225), embed_mode='fold'):
        """
        V7: initialise the bridge so the pretrained ViT blocks receive in-distribution tokens.
        Each level's Linear is set to EXACTLY: un-normalise the dataset normalisation →
        apply the timm model's normalisation → resize the s×s patch to 16×16 (bilinear,
        antialiased when shrinking) → timm's trained 16×16 patch conv. All four steps are
        linear, so they fold into the existing Linear weights; nothing changes shape.
        Position: timm's 14×14 pos-embed grid, kept learnable and sampled at patch centres.
        With a random bridge the frozen probe was 5.26%; with this init it is 56.77%,
        before any training (analysis/diag_bridge_transfer.py, 2026-10-14).
        """
        conv = timm_model.patch_embed.proj                           # Conv2d(3, D, 16, stride=16)
        p = conv.kernel_size[0]
        w = conv.weight.float()                                     # (D, 3, p, p)
        t_mean = torch.tensor(timm_model.pretrained_cfg.get('mean', (0.5, 0.5, 0.5)))
        t_std  = torch.tensor(timm_model.pretrained_cfg.get('std',  (0.5, 0.5, 0.5)))
        d_mean, d_std = torch.tensor(data_mean), torch.tensor(data_std)
        # x_timm = a * x_data + b   (per channel)
        a = d_std / t_std
        b = (d_mean - t_mean) / t_std

        for z, s in zip(range(4), (64, 32, 16, 8)):
            # resize operator R: (p*p, s*s), built by resizing one-hot images
            eye = torch.eye(s * s).view(s * s, 1, s, s)
            R = F.interpolate(eye, size=(p, p), mode='bilinear', align_corners=False,
                              antialias=(s > p)).view(s * s, p * p).T
            W = torch.einsum('dcq,qk->dck', w.view(w.shape[0], 3, p * p), R)    # (D, 3, s*s)
            bias = conv.bias.float() + (W.sum(-1) * b).sum(-1)                  # constant term from b
            W = W * a.view(1, 3, 1)
            lin = self.projections[str(z)]
            lin.weight.copy_(W.reshape(w.shape[0], 3 * s * s))
            lin.bias.copy_(bias)

        n = int((timm_model.pos_embed.shape[1] - timm_model.num_prefix_tokens) ** 0.5)
        grid = timm_model.pos_embed[:, timm_model.num_prefix_tokens:].reshape(1, n, n, -1).permute(0, 3, 1, 2)
        self.pos_grid = nn.Parameter(grid.detach().float().clone())         # (1, D, n, n)
        self.content_norm = nn.Identity()       # timm tokens already have the scale the blocks expect
        self.scale_embed.weight.zero_()
        self.pos_gain.fill_(1.0)
        self.pos_mode = 'timm'
        self.image_size = float(image_size)
        self.native_patch = float(p)
        if embed_mode == 'merge':
            # one shared, unmodified pretrained patch conv for every level (replaces the per-level folds)
            self.native_conv = nn.Conv2d(3, w.shape[0], kernel_size=p, stride=p)
            self.native_conv.weight.copy_(conv.weight.float())
            self.native_conv.bias.copy_(conv.bias.float())
            self.register_buffer('norm_a', a.view(1, 3, 1, 1).clone())
            self.register_buffer('norm_b', b.view(1, 3, 1, 1).clone())
            self.projections = nn.ModuleDict()
            self.embed_mode = 'merge'
        return self

    def forward_batch(self, bt):
        """BatchTokens -> (B, N, D): one content call per level for the whole batch, scattered into each
        image's token slots, plus one position lookup for all B*N tokens. Same values as stacking
        forward() per image, with far fewer kernel launches."""
        parts, dests = [], []
        for z in range(4):
            P = bt.levels.get(z)
            if P is None or P.shape[0] == 0:
                continue
            parts.append(self._merged_content({z: P}) if self.embed_mode == 'merge' else self.embed_content({z: P}))
            dests.append(bt.dest[z])
        content = torch.cat(parts, dim=0)
        flat = content.new_zeros(bt.B * bt.N, self.embed_dim)
        flat[torch.cat(dests)] = content
        pe = self.pos_embed(bt.positions.reshape(-1, bt.positions.shape[-1])).to(flat.dtype)
        return (flat + self.pos_gain * pe).view(bt.B, bt.N, self.embed_dim)

    def forward(self, patches_by_level, positions):
        """
        patches_by_level: {0: (n0, d0), 1: (n1, d1), 2: (n2, d2), 3: (n3, d3)}
        positions: (N, 3) [X, Y, Z] or (N, 4) [X, Y, Z, side] float tensor

        Returns: (N, embed_dim) — no loops, no .item()
        """
        if not any(z in patches_by_level and patches_by_level[z].shape[0] > 0 for z in range(4)):
            return torch.zeros(positions.shape[0], self.embed_dim, device=positions.device)

        content = (self._merged_content(patches_by_level) if self.embed_mode == 'merge'
                   else self.embed_content(patches_by_level))
        return content + self.pos_gain * self.pos_embed(positions).to(content.dtype)   # (N, D)


class PredictorBlock(nn.Module):
    """
    V3: Added Dropout(0.1) to MLP — standard I-JEPA SSL predictor regularization
    to prevent trivial constant-prediction collapse.
    """
    def __init__(self, embed_dim=768, heads=8, is_cross=False):
        super().__init__()
        self.is_cross = is_cross
        self.attn = nn.MultiheadAttention(embed_dim, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),   # V3: SSL predictor regularization
            nn.Linear(embed_dim * 2, embed_dim)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, context=None, context_mask=None):
        if self.is_cross and context is not None:
            attn_out, _ = self.attn(query=x, key=context, value=context,
                                    key_padding_mask=context_mask)
        else:
            attn_out, _ = self.attn(query=x, key=x, value=x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.mlp(x))
        return x


class CrossAttentionPredictor(nn.Module):
    def __init__(self, embed_dim=768, depth=3, heads=8):
        super().__init__()
        self.depth = depth
        self.layers = nn.ModuleList([
            PredictorBlock(embed_dim=embed_dim, heads=heads, is_cross=(i == 0))
            for i in range(depth)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, context_tokens, target_queries, context_mask=None, target_mask=None):
        x = self.layers[0](target_queries, context=context_tokens, context_mask=context_mask)
        for layer in self.layers[1:]:
            x = layer(x)
        x = self.final_norm(x)
        if target_mask is not None:
            mask_weight = (~target_mask).float().unsqueeze(-1) if target_mask.dtype == torch.bool \
                          else (1.0 - target_mask.float()).unsqueeze(-1)
            x = x * mask_weight
        return x


class ScaleAwareAttentivePool(nn.Module):
    """
    V3 Scale-Aware Attentive Pooling — level bias embeddings NOW ACTIVATED.
    Previously declared but unused (V2 bug). Now adds learnable per-level key
    biases before cross-attention, letting the model differentially weight
    coarse background tokens vs fine-grained detail tokens.
    """
    def __init__(self, embed_dim=768, num_heads=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.cls_token  = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.level_bias = nn.Embedding(4, embed_dim)   # V3: activated
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        # V4 FIX: initialize level biases to zero, not default std≈1.
        # Default nn.Embedding init has std≈1 which swamps ViT token magnitudes
        # (after LayerNorm, tokens have std≈1 too — a random std=1 offset
        #  makes attention keys ~random at init, destroying signal for first epochs).
        nn.init.zeros_(self.level_bias.weight)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens, level_ids=None):
        """
        tokens:    (B, N, D)
        level_ids: (N,) or (B, N) long tensor with values in {0,1,2,3}
        """
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(0)
        B, N, D = tokens.shape
        cls = self.cls_token.expand(B, -1, -1)   # (B, 1, D)

        if level_ids is not None:
            lvl = level_ids.to(tokens.device)
            if lvl.dim() == 1:
                lvl = lvl.unsqueeze(0).expand(B, -1)   # (B, N)
            keys = tokens + self.level_bias(lvl)        # learnable scale bias on keys
        else:
            keys = tokens

        out, _ = self.attn(query=cls, key=keys, value=tokens)
        return self.norm(out.squeeze(1))   # (B, D)


class BatchTokens:
    """
    Batched tokenizer output for B images with N tokens each.
      levels:    {z: (M_z, C*s*s)} patches of level z from ALL images, concatenated
      dest:      {z: (M_z,)} flat destination slot (b * N + j) of each patch, j = its index in
                 image b's coarse -> fine token order
      positions: (B, N, 4) [x, y, level, side] in each image's token order
    The bridge embeds each level for the whole batch in one call and scatters into (B, N, D).
    """
    def __init__(self, levels, dest, positions):
        self.levels, self.dest, self.positions = levels, dest, positions

    @property
    def B(self):
        return self.positions.shape[0]

    @property
    def N(self):
        return self.positions.shape[1]


def _with_side(pos):
    """(N, 3) positions -> (N, 4) by appending the level-implied side."""
    if pos.shape[1] > 3:
        return pos
    return torch.cat([pos, (64.0 / (2.0 ** pos[:, 2])).unsqueeze(1)], dim=1)


def pack_tokenized(tokenized):
    """Per-image [(patches_by_level, positions)] -> BatchTokens (fallback for tokenizers without forward_batch)."""
    N = tokenized[0][1].shape[0]
    assert all(q.shape[0] == N for _, q in tokenized), "all images must have the same token count"
    levels, dest = {}, {}
    for b, (pbl, _) in enumerate(tokenized):
        offset = 0
        for z in range(4):
            P = pbl.get(z)
            if P is None or P.shape[0] == 0:
                continue
            n = P.shape[0]
            levels.setdefault(z, []).append(P)
            dest.setdefault(z, []).append(torch.arange(b * N + offset, b * N + offset + n, device=P.device))
            offset += n
    positions = torch.stack([_with_side(q) for _, q in tokenized], dim=0)
    return BatchTokens({z: torch.cat(v) for z, v in levels.items()},
                       {z: torch.cat(v) for z, v in dest.items()}, positions)


def batch_tokenize(tokenizer, imgs):
    """(B, C, H, W) -> BatchTokens. Uses the tokenizer's vectorised forward_batch when it has one."""
    if imgs.dim() == 3:
        imgs = imgs.unsqueeze(0)
    if hasattr(tokenizer, 'forward_batch'):
        return tokenizer.forward_batch(imgs)
    return pack_tokenized(tokenize_images(tokenizer, imgs))


def tokenize_images(tokenizer, imgs):
    """Tokenize a (B, C, H, W) batch -> [(patches_by_level, positions)] per image. Tokenizers with a
    batched scorer (`score_batch`, e.g. greedy 'feature' / 'attention') score the whole batch in one
    pass first; others are called image by image as before."""
    if imgs.dim() == 3:
        imgs = imgs.unsqueeze(0)
    if hasattr(tokenizer, 'score_batch') and tokenizer.batched_scoring:
        maps = tokenizer.score_batch(imgs)
        return [tokenizer(imgs[i], maps=maps[i]) for i in range(imgs.shape[0])]
    return [tokenizer(imgs[i]) for i in range(imgs.shape[0])]


def size_bias(bridge, positions_list, n_prefix=0):
    """Proportional attention (ToMe): additive attention bias log(size) per key token, size = token
    area in native patches (bridge.token_sizes), CENTRED per image on the mean patch log-size.
    Centring keeps the pretrained CLS-vs-patch attention balance: uncentred, every 32px token got
    +log 5.2 relative to CLS, which collapsed the frozen DINOv2 CLS probe (uniform-256: 89.3% -> 27.2%,
    2026-10-16). Only relative token sizes matter now: equal-size tokens -> zero bias.
    n_prefix leading tokens (e.g. CLS) get 0. Returns (B, n_prefix + N)."""
    if torch.is_tensor(positions_list):                    # (B, N, K) batched positions
        B, N, K = positions_list.shape
        logs = torch.log(bridge.token_sizes(positions_list.reshape(-1, K)).clamp_min(1e-6)).view(B, N)
    else:
        logs = torch.stack([torch.log(bridge.token_sizes(q).clamp_min(1e-6)) for q in positions_list])
    logs = logs - logs.mean(dim=1, keepdim=True)
    if n_prefix:
        logs = torch.cat([logs.new_zeros(logs.shape[0], n_prefix), logs], dim=1)
    return logs


class QuadtreeJEPA(nn.Module):
    """
    V3 QuadTree Joint-Embedding Predictive Architecture.
    Updated throughout for the V3 tensor-native tokenizer API.
    New: extract_features_batch() for ~B× faster feature caching.
    """
    # Fixed level boundaries for budget=256  (20+160+60+16)
    L0_END     = 20
    L1_END     = 180   # 20 + 160
    L2_END     = 240   # 180 + 60
    L3_END     = 256   # 240 + 16
    COARSE_END = 180   # L0+L1 = context tokens for coarse→fine

    def __init__(self, base_vit, embed_dim=768, max_seq_len=800,
                 predictor_depth=3, target_budget=256, expander_dim=2048, tokenizer='quadtree',
                 tokenizer_kwargs=None):
        super().__init__()
        self.max_seq_len   = max_seq_len
        self.embed_dim     = embed_dim

        # tokenizer='uniform' is the budget-matched control (256 × 32px). It has no scale
        # hierarchy, so cross-scale masking is disabled and only the random split is used.
        self.tokenizer_kind = tokenizer
        # tokenizer='greedy' is the Quadformer-style score-driven tokenizer (adaptive_tokenizer.py);
        # its tokens come out ordered coarse → fine, so cross-scale masking still applies.
        self.cross_scale    = tokenizer in ('quadtree', 'greedy')
        self.random_split_only = False             # ablation switch: disable cross-scale masking
        self.prop_attn = False                     # proportional attention (log token-size key bias)
        if tokenizer == 'quadtree':
            self.tokenizer = QuadtreeTokenizer(target_budget=target_budget, max_level=3, **(tokenizer_kwargs or {}))
        elif tokenizer == 'uniform':
            self.tokenizer = UniformTokenizer(**(tokenizer_kwargs or {}))
        elif tokenizer == 'greedy':
            from adaptive_tokenizer import GreedyQuadtreeTokenizer
            self.tokenizer = GreedyQuadtreeTokenizer(budget=target_budget, **(tokenizer_kwargs or {}))
        else:
            raise ValueError(f"unknown tokenizer: {tokenizer}")
        self.z_bridge      = ZAxisFusionBridge(embed_dim=embed_dim)
        self.pooler        = ScaleAwareAttentivePool(embed_dim=embed_dim)

        self.context_encoder = base_vit

        # V6 (I-3): the teacher has its OWN input path — an EMA copy of the bridge as
        # well as of the encoder. Previously the online bridge fed both branches, so
        # it could change student and teacher inputs together, unprotected by the EMA.
        self.target_encoder  = copy.deepcopy(base_vit)
        self.target_bridge   = copy.deepcopy(self.z_bridge)
        for param in list(self.target_encoder.parameters()) + list(self.target_bridge.parameters()):
            param.requires_grad = False

        # V6 (I-11): predictor queries are a learned mask token + target POSITIONS only.
        # Previously the queries were the target tokens themselves (pixel content
        # included), letting the predictor reproduce the teacher without the context.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.predictor = CrossAttentionPredictor(embed_dim=embed_dim, depth=predictor_depth)

        # V6 (I-4/I-6): image-level embedding for variance/covariance regularisation.
        # Statistics over tokens were satisfied by positional variety while every
        # image had the same features (canary: Var≈0.01 with img_cos=0.999).
        self.expander = nn.Sequential(
            nn.Linear(embed_dim, expander_dim),
            nn.LayerNorm(expander_dim),
            nn.GELU(),
            nn.Linear(expander_dim, expander_dim),
        )

        # Precomputed fixed level_ids buffer — same for every image (deterministic budget)
        level_ids = torch.cat([
            torch.zeros(self.L0_END,                     dtype=torch.long),   # 20  → L0
            torch.ones (self.L1_END  - self.L0_END,      dtype=torch.long),   # 160 → L1
            torch.full ((self.L2_END - self.L1_END,), 2, dtype=torch.long),   # 60  → L2
            torch.full ((self.L3_END - self.L2_END,), 3, dtype=torch.long),   # 16  → L3
        ])   # (256,)
        if not self.cross_scale:   # uniform grid: every token is a level-1 (32px) patch
            level_ids = torch.full((self.L3_END,), UniformTokenizer.LEVEL, dtype=torch.long)
        self.register_buffer('level_ids', level_ids)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def update_target_encoder(self, momentum=0.996):
        """EMA update of the whole teacher path: bridge + encoder."""
        with torch.no_grad():
            pairs = [(self.context_encoder, self.target_encoder), (self.z_bridge, self.target_bridge)]
            for online, target in pairs:
                for p_ctx, p_tgt in zip(online.parameters(), target.parameters()):
                    p_tgt.data.lerp_(p_ctx.data, 1.0 - momentum)

    def _tokenize_single(self, img):
        """Tokenize one (C,H,W) image → (256, D) token tensor."""
        if img.dim() == 4:
            img = img.squeeze(0)
        pbl, pos = self.tokenizer(img)
        return self.z_bridge(pbl, pos)   # (256, D)

    def init_bridge_from_timm(self, model_name='vit_base_patch16_224', image_size=504, embed_mode='fold'):
        """V7: timm-initialised bridge (see ZAxisFusionBridge.init_from_timm); teacher copy re-synced."""
        import timm
        src = timm.create_model(model_name, pretrained=True, num_classes=0)
        device = next(self.z_bridge.parameters()).device
        self.z_bridge.init_from_timm(src, image_size=image_size, embed_mode=embed_mode).to(device)
        self.target_bridge = copy.deepcopy(self.z_bridge)
        for param in self.target_bridge.parameters():
            param.requires_grad = False
        # CLS readout (feature extraction only; not used by the SSL objective): timm's trained
        # class token plus its position embedding, prepended when readout='cls' / 'cls+mean4'.
        if getattr(src, 'cls_token', None) is not None:
            cls = src.cls_token + src.pos_embed[:, :1]
            self.cls_token = nn.Parameter(cls.detach().float().clone().to(device))
        return self

    def image_embedding(self, context_out):
        """(B, N, D) student tokens → (B, E) per-image embedding for variance/covariance."""
        return self.expander(context_out.mean(dim=1))

    def _sample_split(self, device, bidirectional, n_tokens=None):
        """Returns (context_idx, target_idx) token indices, shared across the batch.
        Tokens are ordered coarse → fine; the coarsest ~70% (180 of 256) form the coarse set."""
        n = n_tokens or self.L3_END
        coarse_end = round(n * self.COARSE_END / self.L3_END)     # 180 for 256 tokens
        mask_mode = torch.rand(1).item() if self.training else 0.0
        if (not self.cross_scale or self.random_split_only) and self.training:
            mask_mode = 1.0                        # random split only (uniform grid, or ablation)
        if mask_mode < 0.5:
            # Mode A: cross-scale prediction (coarse→fine, or fine→coarse)
            coarse = torch.arange(0, coarse_end, device=device)
            fine   = torch.arange(coarse_end, n, device=device)
            is_c2f = (torch.rand(1).item() > 0.5) if (bidirectional and self.training) else True
            return (coarse, fine) if is_c2f else (fine, coarse)
        # Mode B: random token split
        perm = torch.randperm(n, device=device)
        return perm[:coarse_end], perm[coarse_end:]

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, img, bidirectional=True):
        if img.dim() == 3:
            img = img.unsqueeze(0)
        return self.forward_batch(img, bidirectional=bidirectional)

    def forward_batch(self, imgs, bidirectional=True):
        """
        I-JEPA-style forward for a batch of images.
          student: online bridge → context tokens only → context_encoder
          teacher: EMA bridge → ALL 256 tokens → EMA encoder → LayerNorm → target slots
          predictor: context + (mask token + target positions) → predicted targets
        Returns (predicted_targets, true_targets, context_out, t_len).
        """
        B = imgs.shape[0]
        bt = batch_tokenize(self.tokenizer, imgs)                   # vectorised tokenization (BatchTokens)
        bias = size_bias(self.z_bridge, bt.positions) if self.prop_attn else None

        student_tokens = self.z_bridge.forward_batch(bt)                                        # (B, N, D)
        query_pos      = self.z_bridge.pos_embed(bt.positions.reshape(-1, bt.positions.shape[-1])).view(
                             bt.B, bt.N, -1)                                                    # (B, N, D)

        ctx_idx, tgt_idx = self._sample_split(imgs.device, bidirectional, n_tokens=student_tokens.shape[1])
        context_out = self.context_encoder(student_tokens[:, ctx_idx],
                                           attn_bias=None if bias is None else bias[:, ctx_idx])

        with torch.no_grad():
            teacher_tokens = self.target_bridge.forward_batch(bt)
            teacher_out    = self.target_encoder(teacher_tokens, attn_bias=bias)              # (B, 256, D)
            true_targets   = F.layer_norm(teacher_out, (teacher_out.shape[-1],))[:, tgt_idx]

        queries = self.mask_token.to(query_pos.dtype) + query_pos[:, tgt_idx]
        predicted_targets = self.predictor(context_out, queries)
        return predicted_targets, true_targets, context_out, len(tgt_idx)

    # ── Feature Extraction ───────────────────────────────────────────────────

    @torch.no_grad()
    def extract_features(self, img, multi_layer=True):
        """
        Single-image feature extraction for compatibility.
        For batch use, prefer extract_features_batch() — ~B× faster.
        """
        self.context_encoder.eval()
        if img.dim() == 4:
            img = img.squeeze(0)

        tokens = self._tokenize_single(img).unsqueeze(0)   # (1, 256, D)

        if multi_layer:
            layer_outputs = self.context_encoder(tokens, return_layer_outputs=True)
            # V4: return_layer_outputs is now guaranteed to work (vit.py V4).
            # The previous else-fallback did a second full forward pass — removed.
            agg = torch.stack(layer_outputs[-4:], dim=0).mean(dim=0)   # (1, 256, D)
            mean_pooled = agg.mean(dim=1)                               # (1, D)
        else:
            out = self.context_encoder(tokens)    # (1, 256, D)
            mean_pooled = out.mean(dim=1)         # (1, D)

        return F.normalize(mean_pooled, p=2, dim=-1)   # (1, D)

    @torch.no_grad()
    def extract_features_batch(self, imgs, multi_layer=True, readout="mean4"):
        """
        V3: Batched feature extraction — one GPU forward for the entire batch.
        Replaces the B-serial-calls pattern in extract_cub_features().
        ~B× faster (B=16 → 16× fewer GPU kernel launches).
        """
        self.context_encoder.eval()
        B = imgs.shape[0]

        bt = batch_tokenize(self.tokenizer, imgs)
        tokens_batch = self.z_bridge.forward_batch(bt)                                    # (B, N, D)
        positions = bt.positions
        bias = (lambda n_prefix: size_bias(self.z_bridge, positions, n_prefix)) if self.prop_attn else (lambda n_prefix: None)

        if readout in ('cls', 'cls+mean4'):
            # Prepend the stored CLS token; read its final-layer (normed) output.
            # 'cls+mean4' concatenates it with the mean-of-last-4 patch readout (2D dims),
            # like DINOv2's linear-probe protocol (CLS + averaged patch tokens).
            if getattr(self, 'cls_token', None) is None:
                raise RuntimeError("readout='cls' needs a CLS token — call init_bridge_from_timm() first")
            cls = self.cls_token.to(tokens_batch.dtype).expand(B, -1, -1)
            outs = self.context_encoder(torch.cat([cls, tokens_batch], dim=1), return_layer_outputs=True,
                                        attn_bias=bias(1))
            cls_feat = F.normalize(outs[-1][:, 0], p=2, dim=-1)
            if readout == 'cls':
                return cls_feat
            patch = torch.stack(outs[-4:], dim=0).mean(dim=0)[:, 1:].mean(dim=1)
            return torch.cat([cls_feat, F.normalize(patch, p=2, dim=-1)], dim=-1)   # (B, 2D)

        # Single batched ViT forward
        if multi_layer:
            layer_outputs = self.context_encoder(tokens_batch, return_layer_outputs=True, attn_bias=bias(0))
            # V4: return_layer_outputs is now guaranteed to work (vit.py V4).
            # The previous else-fallback called context_encoder a second time —
            # that was a full extra GPU forward pass executed silently if the list
            # check ever failed. Dead code removed.
            agg = torch.stack(layer_outputs[-4:], dim=0).mean(dim=0)   # (B, 256, D)
            mean_pooled = agg.mean(dim=1)                               # (B, D)
        else:
            out = self.context_encoder(tokens_batch, attn_bias=bias(0))   # (B, N, D)
            mean_pooled = out.mean(dim=1)              # (B, D)

        return F.normalize(mean_pooled, p=2, dim=-1)   # (B, D)


class QuadtreeClassifier(nn.Module):
    """
    V3 End-to-End Downstream Classifier.
    FIXED: properly handles any batch size B≥1 (V2 was broken for B>1).
    Single batched ViT forward for the whole batch → high Tensor Core utilisation.
    """
    def __init__(self, jepa_model, num_classes=200, hidden_dim=512, dropout=0.2, readout='auto'):
        super().__init__()
        self.tokenizer       = jepa_model.tokenizer
        self.z_bridge        = jepa_model.z_bridge
        self.context_encoder = jepa_model.context_encoder
        self.max_seq_len     = jepa_model.max_seq_len
        self.pooler          = ScaleAwareAttentivePool(embed_dim=jepa_model.z_bridge.embed_dim)

        # V7 readout: 'cls' prepends the pretrained CLS token and classifies its final output.
        # The attentive pooler ('pooler') starts from a near-zero query, so it effectively averages
        # patch tokens and learns very slowly: with a frozen DINOv2 backbone it reached 1% train
        # accuracy in 150 steps where a linear layer on CLS reached 100% (2026-10-15). 'auto' uses
        # CLS when the model has one (timm-initialised bridge), else the pooler.
        has_cls = getattr(jepa_model, 'cls_token', None) is not None
        self.readout = ('cls' if has_cls else 'pooler') if readout == 'auto' else readout
        if self.readout == 'cls':
            assert has_cls, "readout='cls' needs jepa_model.cls_token (call init_bridge_from_timm)"
            self.cls_token = jepa_model.cls_token          # shared Parameter, fine-tuned with the backbone
        self.prop_attn = getattr(jepa_model, 'prop_attn', False)

        # Copy precomputed level_ids as a registered buffer
        self.register_buffer('level_ids', jepa_model.level_ids.clone())

        self.head = nn.Sequential(
            nn.LayerNorm(jepa_model.z_bridge.embed_dim),
            nn.Linear(jepa_model.z_bridge.embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def _tokenize_batch(self, imgs):
        """Tokenize all images → tokens (B, N, D) and per-token level ids (B, N).
        Level ids come from each token's position, so per-image level layouts
        (greedy tokenizer) are handled; for the fixed-quota tokenizer they equal level_ids."""
        bt = batch_tokenize(self.tokenizer, imgs)            # vectorised tokenization (BatchTokens)
        self._positions = bt.positions                       # (B, N, 4), kept for the proportional-attention bias
        tokens = self.z_bridge.forward_batch(bt)
        levels = bt.positions[..., 2].long()
        return tokens, levels

    def forward(self, imgs):
        if imgs.dim() == 3:
            imgs = imgs.unsqueeze(0)   # (C,H,W) → (1,C,H,W)

        tokens_batch, lvl = self._tokenize_batch(imgs)     # (B, N, D), (B, N)
        bias = (lambda n: size_bias(self.z_bridge, self._positions, n)) if self.prop_attn else (lambda n: None)

        if self.readout == 'cls':
            cls = self.cls_token.to(tokens_batch.dtype).expand(tokens_batch.shape[0], -1, -1)
            out = self.context_encoder(torch.cat([cls, tokens_batch], dim=1), attn_bias=bias(1))   # (B, 1+N, D)
            return self.head(out[:, 0])                                                            # (B, num_classes)

        context_out  = self.context_encoder(tokens_batch, attn_bias=bias(0))  # (B, N, D)
        # Scale-aware pooling with activated level biases (V3)
        pooled = self.pooler(context_out, level_ids=lvl)   # (B, D)
        return self.head(pooled)                            # (B, num_classes)


def collate_quadtree_batch(batch, tokenizer, z_bridge, max_seq_len=800, device='cuda'):
    """
    V3 collate: updated for tensor-based tokenizer API.
    All images produce exactly 256 tokens → no padding needed.
    """
    images, labels = zip(*batch)
    batch_tokens = []

    for img in images:
        if img.dim() == 4:
            img = img.squeeze(0)
        pbl, pos = tokenizer(img)
        tokens   = z_bridge(pbl, pos)
        seq_len  = min(tokens.shape[0], max_seq_len)
        batch_tokens.append(tokens[:seq_len])

    # All same length (256) — deterministic budget
    padded = torch.stack(batch_tokens, dim=0)   # (B, 256, D)
    labels_tensor = torch.tensor(labels, dtype=torch.long, device=device)
    return padded, labels_tensor

# ============================================================================
#  V6 SSL objective helpers — shared by the CUB and plant pipelines
# ============================================================================

def invariance_loss(pred, true):
    """
    I-5: cosine distance per token, summed over D (no 768× dilution). Range [0, 2].
    The previous element-wise-mean MSE on unit vectors equals (2 - 2cos) / 768.
    """
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(true.float(), dim=-1)
    return (1.0 - (p * t).sum(dim=-1)).mean()


def variance_covariance_loss(z, gamma=1.0):
    """
    I-4 / I-6 / I-7 over IMAGES. z: (B, E), one row per image.
    Returns (variance hinge, raw off-diagonal covariance penalty).
    """
    z = z.float()
    z = z - z.mean(dim=0)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = F.relu(gamma - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diagonal(cov))
    return var_loss, (off_diag ** 2).sum() / z.shape[1]


def ssl_param_groups(model, backbone_lr, new_lr, weight_decay=0.05, bridge_lr=None):
    """
    AdamW groups for SSL. The pretrained context_encoder gets backbone_lr, the bridge
    gets bridge_lr (default new_lr; pass backbone_lr when the bridge is timm-initialised
    so training can't wash out what it inherited), everything else new_lr.
    Biases, norms, embeddings, pos grid, mask token and pos_gain get no weight decay.
    Frozen teacher params (requires_grad=False) are excluded.
    """
    backbone_ids = {id(p) for p in model.context_encoder.parameters()}
    bridge_ids = {id(p) for p in model.z_bridge.parameters()}
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim < 2 or any(k in name for k in ('scale_embed', 'mask_token', 'pos_grid'))
        kind = 'backbone' if id(p) in backbone_ids else 'bridge' if id(p) in bridge_ids else 'new'
        groups.setdefault((kind, no_decay), []).append(p)
    lrs = {'backbone': backbone_lr, 'bridge': new_lr if bridge_lr is None else bridge_lr, 'new': new_lr}
    return [{'params': ps, 'lr': lrs[kind], 'weight_decay': 0.0 if nd else weight_decay}
            for (kind, nd), ps in groups.items()]


def scale_relative_param_groups(named_params, base_lr, ref_rms, weight_decay=0.05, prefix=""):
    """
    One AdamW group per tensor with lr = base_lr * RMS(tensor) / ref_rms, so every tensor moves by
    the same RELATIVE amount per step as a reference tensor trained at base_lr. Needed for the
    timm-folded bridge: its level-0/1 weights are ~1e-4..1e-3 per element (the 64->16 / 32->16
    resize spreads each conv weight over 16 / 4 pixels), so a plain lr of 5e-5 rewrote them by
    tens of percent per Adam step and fine-tuning stayed at chance (2026-10-15).
    1-D tensors (biases, gains) get no weight decay.
    """
    groups = []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        rms = p.detach().float().pow(2).mean().sqrt().item()
        groups.append({'params': [p], 'lr': base_lr * max(rms, 1e-12) / ref_rms,
                       'weight_decay': 0.0 if p.ndim < 2 else weight_decay, 'name': f'{prefix}{name}'})
    return groups
