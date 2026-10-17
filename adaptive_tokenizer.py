"""
Greedy, score-driven quadtree tokenizer with a configurable token budget
(the splitting scheme of Quadformer, Ronen et al., CVPRW 2023, adapted to this repo).

Differences from QuadtreeTokenizer (fixed per-level quotas 20/160/60/16):
  * One global greedy loop: repeatedly split the highest-scoring splittable patch
    until the budget is reached. Busy images get more fine patches, simple ones fewer.
  * Any budget of the form n_roots + 3k (512px image, 64px roots: 64, 100, 121, 196, 256, ...).
  * Pluggable scorer:
      'variance'  — luminance variance of the patch (the current repo criterion)
      'pixelblur' — MSE(p, up(down(p, rep))): what is lost if the patch is embedded at
                    rep×rep (Quadformer's scorer-free baseline)
      'feature'   — frozen ImageNet ShuffleNetV2×0.5; MSE between features of the image
                    and of the image blurred to the patch's token resolution, pooled over
                    the patch (Quadformer's main scorer)
  * Output format matches QuadtreeTokenizer: ({level: (n_l, 3*s*s)}, positions (N, 3) [x, y, level]),
    tokens ordered coarse → fine, so the bridge, cross-scale split (first 180 = coarsest)
    and feature extraction work unchanged. Level index z means patch side 64 / 2**z.

Why min_patch defaults to 16: with the timm-folded bridge every token is a 16×16
embedding, so a 16px patch is already embedded at full pixel resolution. Splitting it
into four 8px tokens adds tokens but no pixel information (pixel-blur benefit is 0).
min_patch=8 is kept available for comparison with the fixed-quota tokenizer.
"""
import heapq
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LUMA = (0.2989, 0.5870, 0.1140)


class GreedyQuadtreeTokenizer(nn.Module):
    def __init__(self, budget=256, max_patch=64, min_patch=16, rep=16, scorer='pixelblur',
                 glimpse_model='vit_base_patch14_reg4_dinov2.lvd142m', glimpse_size=224):
        """scorer='attention': split where a frozen pretrained ViT's CLS token attends in its last layer,
        from a cheap low-resolution 'glimpse' (glimpse_size px). Default glimpse model is DINOv2 with
        registers, whose attention maps lack the high-norm artefact tokens of plain DINOv2."""
        super().__init__()
        assert max_patch in (64, 32) and min_patch in (8, 16, 32) and min_patch <= max_patch
        self.budget, self.max_patch, self.min_patch, self.rep = budget, max_patch, min_patch, rep
        self.scorer = scorer
        self.sizes = []
        s = max_patch
        while s >= min_patch:
            self.sizes.append(s); s //= 2
        self._feat = None
        self._glimpse = None
        self.glimpse_size = glimpse_size
        if scorer == 'attention':
            import timm
            g = timm.create_model(glimpse_model, pretrained=True, num_classes=0, dynamic_img_size=True).eval()
            for p in g.parameters():
                p.requires_grad = False
            self._glimpse = g
            self.register_buffer('_g_mean', torch.tensor(g.pretrained_cfg.get('mean', (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
            self.register_buffer('_g_std', torch.tensor(g.pretrained_cfg.get('std', (0.229, 0.224, 0.225))).view(1, 3, 1, 1))
        if scorer == 'feature':
            import torchvision
            net = torchvision.models.shufflenet_v2_x0_5(
                weights=torchvision.models.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1)
            # conv1 → maxpool → stage2..4 → conv5: stride 32 feature map
            self._feat = nn.Sequential(net.conv1, net.maxpool, net.stage2, net.stage3, net.stage4, net.conv5).eval()
            for p in self._feat.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        # the frozen scorer must stay in eval mode, or model.train() would update its BatchNorm stats
        super().train(mode)
        for m in (self._feat, self._glimpse):
            if m is not None:
                m.eval()
        return self

    @property
    def batched_scoring(self):
        """Feature and attention scorers run a network: score the whole batch at once (score_batch)."""
        return self.scorer in ('feature', 'attention')

    @torch.no_grad()
    def _cls_attention(self, imgs):
        """(B, C, H, W) dataset-normalised images -> (B, 1, H, W) last-layer CLS->patch attention of the
        glimpse model (mean over heads), upsampled to the input size and normalised to mean 1."""
        g = self._glimpse
        B, _, H, W = imgs.shape
        x = F.interpolate(imgs, size=(self.glimpse_size, self.glimpse_size), mode='bilinear',
                          align_corners=False, antialias=True)
        x = (x * torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
             + torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1) - self._g_mean) / self._g_std
        captured = {}
        h = g.blocks[-1].norm1.register_forward_hook(lambda mod, inp, out: captured.__setitem__('x', out))
        try:
            g.forward_features(x.to(next(g.parameters()).dtype))
        finally:
            h.remove()
        xn, attn = captured['x'].float(), g.blocks[-1].attn
        N = xn.shape[1]
        qkv = F.linear(xn, attn.qkv.weight.float(), None if attn.qkv.bias is None else attn.qkv.bias.float())
        qkv = qkv.view(B, N, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k = attn.q_norm(qkv[0]), attn.k_norm(qkv[1])
        a = ((q[:, :, :1] @ k.transpose(-2, -1)) * attn.scale).softmax(-1)          # (B, heads, 1, N)
        a = a[:, :, 0, g.num_prefix_tokens:].mean(1)                                   # (B, n_patches)
        n = int(round(a.shape[1] ** 0.5))
        a = a.view(B, 1, n, n)
        a = a / a.mean(dim=(2, 3), keepdim=True)
        return F.interpolate(a, size=(H, W), mode='bilinear', align_corners=False)

    @torch.no_grad()
    def score_batch(self, imgs):
        """Score maps for a (B, C, H, W) batch in one pass -> list of {patch_size: (gh, gw) cpu tensor}."""
        m = self.max_patch
        B, C, H, W = imgs.shape
        padded = F.pad(imgs, (0, (m - W % m) % m, 0, (m - H % m) % m))
        gray = sum(w * padded[:, c:c + 1] for c, w in enumerate(LUMA))
        if self.scorer == 'attention':
            dens = F.pad(self._cls_attention(imgs), (0, (m - W % m) % m, 0, (m - H % m) % m))
        else:
            f0 = self._feat(padded)
        out = [dict() for _ in range(B)]
        for s in self.sizes[:-1]:
            var = F.avg_pool2d(gray ** 2, s) - F.avg_pool2d(gray, s) ** 2                 # tie-break (B,1,gh,gw)
            if self.scorer == 'attention':
                sc = F.avg_pool2d(dens, s)                                                 # attention density
            else:
                f = max(1, s // self.rep)
                Hp, Wp = padded.shape[2:]
                blur = F.interpolate(F.interpolate(padded, size=(Hp // f, Wp // f), mode='bilinear',
                                                   align_corners=False, antialias=True),
                                     size=(Hp, Wp), mode='bilinear', align_corners=False)
                diff = (self._feat(blur) - f0).pow(2).mean(1, keepdim=True)
                sc = F.adaptive_avg_pool2d(diff, var.shape[2:])
            sc = (sc + 1e-6 * var)[:, 0].float().cpu()
            for b in range(B):
                out[b][s] = sc[b]
        return out

    @staticmethod
    def level_of(size):
        return {64: 0, 32: 1, 16: 2, 8: 3}[size]

    # ── scoring: one (g, g) score map per patch size ──────────────────────────
    def _patches(self, img, s):
        C = img.shape[0]
        g_h, g_w = img.shape[1] // s, img.shape[2] // s
        return img.unfold(1, s, s).unfold(2, s, s).permute(1, 2, 0, 3, 4).reshape(g_h * g_w, C, s, s), (g_h, g_w)

    @torch.no_grad()
    def _score_maps(self, img):
        maps = {}
        if self.scorer == 'feature':
            f0 = self._feat(img.unsqueeze(0))                                        # (1, Cf, H/32, W/32)
        for s in self.sizes[:-1]:                                                    # leaves can't be split
            p, (gh, gw) = self._patches(img, s)
            if self.scorer == 'variance':
                lum = sum(w * p[:, c] for c, w in enumerate(LUMA))
                sc = lum.flatten(1).var(dim=1)
            elif self.scorer == 'pixelblur':
                # loss of embedding this patch as ONE rep×rep token (zero once s <= rep)
                r = min(self.rep, s)
                low = F.interpolate(p, size=(r, r), mode='bilinear', align_corners=False, antialias=True)
                sc = (F.interpolate(low, size=(s, s), mode='bilinear', align_corners=False) - p).pow(2).flatten(1).mean(1)
                if s <= self.rep:   # native or finer: keep a tiny variance tie-break so ordering stays defined
                    sc = sc + 1e-6 * p.flatten(1).var(dim=1)
            elif self.scorer == 'feature':
                f = max(1, s // self.rep)
                H, W = img.shape[1:]
                blur = F.interpolate(F.interpolate(img.unsqueeze(0), size=(H // f, W // f), mode='bilinear',
                                                   align_corners=False, antialias=True),
                                     size=(H, W), mode='bilinear', align_corners=False)
                diff = (self._feat(blur) - f0).pow(2).mean(1, keepdim=True)          # (1, 1, h, w)
                sc = F.adaptive_avg_pool2d(diff, (gh, gw)).flatten()                 # pool over each patch
                sc = sc + 1e-6 * p.flatten(1).var(dim=1)                             # tie-break
            else:
                raise ValueError(self.scorer)
            maps[s] = sc.view(gh, gw).float().cpu()
        return maps

    # ── greedy splitting ──────────────────────────────────────────────────────
    def _greedy_leaves(self, maps, gh, gw, n_splits):
        """Heap-based global greedy splitting (shared by forward and forward_batch, so both select the
        same tokens). maps: {size: (g, g) scores} (torch CPU or numpy). Returns {size: bool leaf mask}."""
        m = self.max_patch
        maps = {k: (v.numpy() if torch.is_tensor(v) else v).tolist() for k, v in maps.items()}
        split = {s: np.zeros(((gh * m) // s, (gw * m) // s), dtype=bool) for s in self.sizes}
        heap = [(-maps[m][r][c], m, r, c) for r in range(gh) for c in range(gw)] if m in maps else []
        heapq.heapify(heap)
        for _ in range(n_splits):
            if not heap:
                break
            _, s, r, c = heapq.heappop(heap)
            split[s][r, c] = True
            child = s // 2
            if child in maps:                                     # children are themselves splittable
                for dr in (0, 1):
                    for dc in (0, 1):
                        rr, cc = 2 * r + dr, 2 * c + dc
                        heapq.heappush(heap, (-maps[child][rr][cc], child, rr, cc))
        # a patch exists if its parent was split (or it is a root); it is a leaf if not split itself
        exists = {m: np.ones((gh, gw), dtype=bool)}
        for s in self.sizes[1:]:
            exists[s] = split[s * 2].repeat(2, 0).repeat(2, 1)
        return {s: exists[s] & ~split[s] for s in self.sizes}

    @torch.no_grad()
    def forward_batch(self, imgs):
        """Vectorised forward for a (B, C, H, W) batch -> BatchTokens. Scores the batch once, runs the
        (cheap, CPU) greedy split per image with the same helper as forward, then extracts every level's
        patches and positions for the whole batch in a few tensor ops."""
        from quadtree_jepa import BatchTokens
        B, C, H, W = imgs.shape
        m = self.max_patch
        padded = F.pad(imgs, (0, (m - W % m) % m, 0, (m - H % m) % m))
        gh, gw = padded.shape[2] // m, padded.shape[3] // m
        n_splits = max(0, (self.budget - gh * gw) // 3)
        maps = self.score_batch(imgs) if self.batched_scoring else [self._score_maps(padded[b]) for b in range(B)]
        leaves = [self._greedy_leaves(maps[b], gh, gw, n_splits) for b in range(B)]
        masks = {s: torch.from_numpy(np.stack([lv[s].reshape(-1) for lv in leaves])).to(imgs.device) for s in self.sizes}
        counts = torch.stack([masks[s].sum(1) for s in self.sizes], dim=1)            # (B, n_sizes)
        N = int(counts.sum(1)[0])
        assert bool((counts.sum(1) == N).all()), "greedy tokenizer produced unequal token counts"
        offsets = torch.cumsum(counts, dim=1) - counts                                 # level start per image
        base = (torch.arange(B, device=imgs.device) * N).unsqueeze(1)
        levels, dest, pos_flat = {}, {}, padded.new_zeros(B * N, 4)
        for li, s in enumerate(self.sizes):
            mk = masks[s]                                                              # (B, G)
            if not bool(mk.any()):
                continue
            g_h, g_w = padded.shape[2] // s, padded.shape[3] // s
            allp = padded.unfold(2, s, s).unfold(3, s, s).permute(0, 2, 3, 1, 4, 5).reshape(B, g_h * g_w, C * s * s)
            z = self.level_of(s)
            rank = torch.cumsum(mk.long(), dim=1) - 1                                  # index within level
            d = (base + offsets[:, li:li + 1] + rank)[mk]
            idx = torch.arange(g_h * g_w, device=imgs.device).unsqueeze(0).expand(B, -1)[mk]
            levels[z], dest[z] = allp[mk], d
            pos_flat[d] = torch.stack([(idx % g_w).float() * s, (idx // g_w).float() * s,
                                       torch.full_like(idx, z, dtype=torch.float), torch.full_like(idx, s, dtype=torch.float)], 1)
        return BatchTokens(levels, dest, pos_flat.view(B, N, 4))

    def forward(self, image, maps=None):
        """maps: precomputed score maps for this image (from score_batch); computed here if None."""
        if image.dim() == 4:
            image = image.squeeze(0)
        C, H, W = image.shape
        m = self.max_patch
        image = F.pad(image, (0, (m - W % m) % m, 0, (m - H % m) % m))
        gh, gw = image.shape[1] // m, image.shape[2] // m
        n_roots = gh * gw
        n_splits = max(0, (self.budget - n_roots) // 3)

        if maps is None:
            maps = self.score_batch(image.unsqueeze(0)[..., :H, :W])[0] if self.batched_scoring else self._score_maps(image)
        leaves = self._greedy_leaves(maps, gh, gw, n_splits)
        patches_by_level, pos = {z: image.new_zeros(0, C * (64 >> z) ** 2) for z in range(4)}, []
        for s in self.sizes:                                       # coarse → fine
            leaf = torch.from_numpy(leaves[s].flatten()).nonzero().flatten()
            if leaf.numel() == 0:
                continue
            p, (g_h, g_w) = self._patches(image, s)
            idx = leaf.to(image.device)
            z = self.level_of(s)
            patches_by_level[z] = p[idx].reshape(len(idx), -1)
            pos.append(torch.stack([(idx % g_w).float() * s, (idx // g_w).float() * s,
                                    torch.full((len(idx),), float(z), device=image.device),
                                    torch.full((len(idx),), float(s), device=image.device)], dim=1))   # [x, y, level, side]
        return patches_by_level, torch.cat(pos, dim=0)
