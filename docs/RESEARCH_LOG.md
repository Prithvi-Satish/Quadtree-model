# QuadTree-JEPA — Research Log

Shared memory for humans and agents. Read first; append as you go.
Tags: **[M]** measured · **[I]** inferred · **[H]** hypothesis (untested).

---

## Current state (update in place)

- **Plant (18 classes):** 90.65% acc / 88.22% macro F1 **[M]** — from commit `ccf8e04` (2026-08-31): recursive threshold-based tokenizer (variable ≤800 tokens), depth=6 ViT, 15 SSL + 15 fine-tune epochs. **Not** produced by the current K=256 tokenizer. No run log in repo. The preprint currently attributes it to the current method and to 30+20 epochs — must be corrected.
- **CUB-200, current code:** frozen probe **0.90%** top-1, macro precision 0.02%, macro recall 0.88% **[M]** (30-epoch run, 2026-10-14; checkpoint `checkpoints/cub/jepa_cub_epoch30.pt`).
- **CUB-200, older code (2026-09-10):** probe 5.35%, fine-tune 4.42% **[M]** (`cub_run_pretrained.log`, UTF-16).
- **Status (2026-10-16):** Fine-tuned DINOv2-B, 2 seeds: attention-guided greedy quadtree (ViT-S glimpse @168) at 100 tokens = **88.52%** vs uniform-100 85.24% (+3.28) and compute-matched uniform-144 87.93% (+0.59, not decisive); uniform-256 89.09% at ~2x the compute. After V9 vectorisation, attention-100 matches uniform-144 per step (0.15 s), not yet faster.

## Open questions

1. ~~Does the canary confirm position-only collapse?~~ Yes for image-level collapse; the "bridge decays to zero" route is refuted (see canary entry).
2. Does the supervised QuadTree path (ImageNet blocks, no SSL) fine-tune well on CUB? Run 1's 4.42% fine-tune suggests the supervised path itself may be broken. **This gates all SSL work.**
3. Do positional + scale embeddings swamp patch content at init? (`scale_embed` N(0,1) init; sinusoidal PE RMS ≈ 0.71 vs patch projection ≈ 0.5.) **[H]**

---

## Before 2026-10-14 — summary of the August–September (V1–V5) work
Condensed from the retired `mods.md` change log (full text in git history, commit `e46914c`). Figures are as that log reported them; most were not re-verified.
- **Aug 30–31 (plant, V1):** multi-scale tokens, VICReg-style loss, 3-layer predictor, 18-class plant dataset (25,283 images). Plant result 90.65% acc / 88.22% macro F1 from the recursive threshold tokenizer (see Current state for the attribution caveat).
- **Sep 3–4 (V2/V3):**
  - Built: the fixed-quota quadtree (20/160/60/16), attentive pooler with level biases, class-balanced loss, cross-scale masking, multi-layer readout, the vectorised fixed-quota tokenizer and bridge, ViT depth 12.
  - Fixed: a fatal `QuadtreeClassifier` bug for batch > 1.
- **Sep 7 (V4 audit), bugs found:**
  - Probe features were cached with training augmentations.
  - Equalize/AutoContrast/Solarize flattened the luminance histogram, so variance splits became random.
  - The level-bias init was too large.
  - Fixes and additions: DropPath, flip-only TTA, SSL LR warmup, EMA momentum schedule.
- **Sep 17–18 (V5):**
  - Added: LLRD, mixup 0.2, 10-crop TTA, label smoothing 0.05.
  - SSL collapsed: 100-epoch CUB probe 5.82%, inter-image cosine 0.73–0.93.
  - Added `--skip_ssl_ckpt`. Diagnosed the randomly initialised bridge as the reason pretrained blocks gave ~5% (V5-07); this led to the V7 timm-folded bridge.

---

## 2026-10-14 — Full repository audit

### Codebase map
- `quadtree_jepa.py`: tokenizer, ZAxisFusionBridge, predictor, attentive pool, JEPA + classifier.
- `vit_pytorch/vit.py`: rewritten as a headless token→token ViT with DropPath and a timm weight loader. This removed the upstream `ViT(image_size=...)` API; `tests/test_vit.py` fails with `TypeError` **[M]**. Upstream modules (MAE, Dino, distill) still import **[M]**.
- Pipelines: `train_and_evaluate_cub.py`, `train_and_evaluate_jepa.py` (plant).

### Broken scripts [M] (confirmed by running)
- `verify_modifications.py`, `finetune_fast.py`: use the old V2 tokenizer API (`patches, metadata` with dict rows) → `TypeError`. `finetune_fast.py` also builds a depth=6 model.
- `eval_knn.py`, `benchmark_label_efficiency.py`: build ViT with `mlp_dim=2048`; training uses 3072 → `load_state_dict` size mismatch (raised even with `strict=False`).
- `eval_benchmark_fast.py`: reads `train_embeddings_cache.pt`; the plant pipeline now writes `*_cache_v2.pt`.

### Silent-wrong-result risks [I]
- Plant pipeline always reloads `*_cache_v2.pt`, even after retraining.
- CUB `--skip_ssl_ckpt` writes timm features under the same filenames as JEPA features (`cub_train_feats.pt` / `cub_test_feats.pt`).
- `checkpoints/cub/` mixes runs: epochs 5–30 from 2026-10-14, epochs 35–100 from 2026-09-17. A fresh run deletes only `jepa_cub_latest.pt` and the caches, so `--resume` (no number) would pick the old epoch 100.
- CUB fine-tuning saves the best epoch by **test** accuracy (`run_finetuning`, `if acc > best_acc`).
- Label-efficiency benchmark: probe features extracted from augmented images; ImageNet-pretrained JEPA vs from-scratch supervised ViT (unfair); "80/class = 100%" comment is wrong (~7%).
- Three scripts write `confusion_matrix_finetuned.png`; provenance of the preprint figure is unclear.
- Tokenizer at 224px yields 112 tokens vs the fixed 256-entry `level_ids` **[M]**.

### Failure analysis of the CUB SSL run

**Reading the numbers.**
- Invariance loss as logged: `inv = 25·(2−2cos)/768` ⇒ `cos = 1 − 15.36·inv`. Logged 0.04–0.06 ⇒ mean pred/target cosine 0.08–0.39 **[M→I]**.
- Macro precision 0.02% with recall 0.88% ⇒ the probe predicts only ~4 classes ⇒ nearly identical features for every image **[I]**.
- Random-init bridge gives ~5% (Run 1, V5-07 in the retired mods.md; summary above); trained gives 0.90%. Training *removes* image information rather than merely failing to add it **[I]**.

**Mechanisms (ranked).**
- **D1 Predictor copy shortcut** — `quadtree_jepa.py:433, 473`: `predictor(context_out, target_in)`; queries contain target patch content, so the predictor can reproduce the teacher's output without using context. Raising the invariance weight strengthens this. **[I]**
- **D2 Shared bridge** — teacher input comes from the online `z_bridge` (`quadtree_jepa.py:404`); EMA protects only the ViT blocks. **[I]**
- **D3 Position-only global minimum** — if bridge content weights → 0 (weight decay 0.05 at lr 2e-4 pushes there), tokens = PE + scale embed. Invariance → 0 via D1, token-level variance satisfied by positional variety, covariance small. Every term minimized with no image content. **[H — primary]**
- **D4 Wrong statistics axis** — variance/covariance over tokens; only B=20 independent images per batch (image-level covariance rank ≤ 19). **[I]**
- **768× dilution (I-5)** — `F.mse_loss` element-wise mean. Real, but not sufficient: Adam ignores global loss scale, but the inv:var weighting becomes ~1:750. **[I]**

### Hypothesis under test
If D1–D3 hold, the canary will show `match − cross < 0.05`, `img_cos > 0.95`, `img_erank < 3`, and content-projection norms below fresh-init values within 25 steps of resuming from epoch 30. If `cross ≪ match` and `img_cos < 0.8`, look at feature extraction / caching instead.

### Action taken
- Inserted canary in `train_and_evaluate_cub.py` (after the covariance block, before `step_loss`), printing every 25 steps: `match`, `cross`, `img_cos`, `img_erank`, bridge weight norms. Compiles **[M]**. Diagnostic only — remove after.
- Fresh `nn.Linear` weight-matrix norm ≈ 16 for every bridge level (default init scales with input size) — the reference for `bridgeW`.

### Proposed fix order (pending canary)
0. Supervised sanity gate: `--eval_only --skip_ssl_ckpt --finetune`; rescale input embeddings (scale_embed std 0.02, LayerNorm on bridge output).
1. Predictor queries = mask token + PE + scale embed only (I-11).
2. Teacher uses an EMA copy of the bridge and encodes all 256 tokens; targets selected from its output.
3. Cosine invariance loss (I-5) in both pipelines.
4. Anti-collapse stats over images (expander head), or drop VICReg and rely on EMA asymmetry like I-JEPA.
5. No weight decay on bridge, embeddings, LayerNorms, biases.
6. Evaluation hygiene: per-checkpoint caches, per-run folders, validation split, floor/ceiling baselines.

Realistic target: an ImageNet ViT-B/16 linear probe on CUB is ~80% through timm's own patch embedding. The defensible paper claim is how much of that gap the QuadTree path closes.

---

## 2026-10-14 — Canary + content-flow diagnostic results

### Canary (resume from `jepa_cub_epoch30.pt`, steps 0–100, B=20) [M]
| step | match | cross | img_cos | img_erank | bridgeW (L0..L3) |
|---|---|---|---|---|---|
| 0 | 0.735 | 0.726 | 0.999 | 18.7/20 | 15.60 / 15.67 / 15.47 / 15.39 |
| 100 | 0.748 | 0.738 | 0.999 | 18.7/20 | unchanged |
- Logged losses: Inv 0.02, Var 0.00–0.02, Cov ≈ 0.24 with occasional spikes (0.56, 13.6 at step 40 — unexplained).

**Reading:**
- `match − cross ≈ 0.01`: predictions fit another image's targets as well as their own ⇒ targets/predictions are image-independent **[M]**.
- `img_cos 0.999` while the token-level variance hinge is satisfied (Var ≈ 0.01) ⇒ **D4 confirmed** — token-level VICReg is met by positional variety while images are identical **[M]**.
- `bridgeW ≈ 15.5` vs fresh-init 16.0 (default `nn.Linear` init: ‖W‖_F = sqrt(768/3) = 16) ⇒ bridge moved ~3%; it is essentially untrained, **not decayed to zero**. The "W → 0" route of D3 is **refuted** **[M]**.
- `img_erank 18.7/20` contradicted my prediction (<3). The metric was the wrong test: it measures the *shape* of the tiny residual after removing the shared component, not its *size*. Replaced with `resid/shared` below. Lesson: measure magnitude of the image-specific part, not just its rank.

### Content-flow diagnostic (`diag_content_flow.py`, 24 CUB test images) [M]
img_cos of mean-pooled features (1.0 = all images identical); resid/shared = size of image-specific part relative to the shared part.

| Stage | ImageNet init, no SSL | After 30 ep SSL |
|---|---|---|
| bridge content only (W·u) | -0.008 / 7.15 | 0.024 / 4.34 |
| bridge output (content + pos + scale) | 0.892 / 0.35 | 0.909 / 0.32 |
| encoder(content + pos) | 0.921 / 0.29 | **0.999 / 0.036** |
| encoder(content only) | 0.805 / 0.50 | 0.983 / 0.13 |
| encoder(pos only) | 0.986 / 0.12 | 0.999 / 0.028 |
| teacher(content + pos) | 0.920 / 0.29 | 0.999 / 0.036 |
| probe features (extract_features_batch) | 0.950 | 0.997 |
| per-token cos(enc(full), enc(pos only)) | 0.85 | 0.93 |

Token RMS: content 0.70–0.79, position (2D sin-cos + scale embed) 1.18–1.21; scale_embed RMS 0.94–0.99 (default N(0,1) init, never trained down).

**Conclusions:**
1. **Architectural cause [M]:** even before any SSL, position + scale embeddings are ~1.7× larger than patch content, so mean-pooled features are already 92–95% identical across images. The bridge content itself is highly image-specific (img_cos ≈ 0) — the information is there and gets drowned out at the input.
2. **Objective cause [M]:** SSL shrinks the image-specific residual 8× (0.29 → 0.036) in both student and teacher. With image-independent targets and token-level variance, the loss rewards position-only outputs.
3. The predictor copy shortcut (D1) and shared bridge (D2) remain design flaws but are not what's driving the current collapse — content was drowned before they could matter. Still to fix.

### Revised fix order
1. **Input balance (cheap, testable instantly with `diag_content_flow.py imagenet`):** init `scale_embed` at std 0.02, scale the 2D sin-cos PE down (ViT convention: pos-embed std ~0.02), LayerNorm on the content projection. Gate: fresh-model encoder img_cos well below 0.92.
2. **Supervised gate:** fine-tune through the QuadTree path from ImageNet weights, no SSL.
3. **SSL objective:** image-level variance/covariance (pooled embeddings + expander), cosine invariance (I-5), position-only predictor queries (I-11), EMA bridge for teacher (I-3).
4. Track `resid/shared` and `img_cos` during training (replace `img_erank` in the canary).

---

## 2026-10-14 — V6 fixes implemented and smoke-tested

### Changes
- **Bridge input balance** (`ZAxisFusionBridge`): content projections → shared `LayerNorm` (RMS 1); `scale_embed` init std 0.02; position enters as `pos_gain * (sincos + scale_embed)` with learnable `pos_gain` init 0.1. New methods `embed_content()` and `pos_embed()`.
- **I-3 teacher input path:** `target_bridge` = EMA copy of `z_bridge`; `update_target_encoder()` EMAs both. Teacher encodes all 256 tokens; targets = `F.layer_norm(teacher_out)[:, tgt_idx]`. `target_norm` module removed (it only ever ran under no_grad).
- **I-11 predictor queries:** `mask_token + z_bridge.pos_embed(target positions)` — no target content.
- **I-4/I-6/I-7 image-level statistics:** `expander` (768→2048→2048) on mean-pooled context tokens; `variance_covariance_loss` over images.
- **I-5:** `invariance_loss` = cosine distance summed over D.
- `ssl_param_groups()`: no weight decay on 1-D params, `scale_embed`, `mask_token`; teacher excluded. Used by both pipelines.
- Single-image `forward()` now routes through `forward_batch()` (plant pipeline keeps working; it now also gets random-split mode B).
- CUB: `--run_name` (default `v6`) → `checkpoints/cub/<run_name>/` for checkpoints, caches and fine-tune weights; timm features cached as `timm_*_feats.pt`. Canary now reports `resid/shared` and `pos_gain` instead of `img_erank`.
- Plant: image-level var/cov over the 16 accumulated images; caches named after the producing checkpoint and deleted after fresh pretraining.
- **Old checkpoints are incompatible** with the V6 model (new/removed keys); retraining required.

### CPU smoke test (depth-2 ViT, 3 random images) [M]
- Perturbing level-2/3 bridge weights in eval (coarse→fine) changes predictions by exactly 0 (I-11 holds) and teacher targets by exactly 0 (I-3 holds).
- EMA moves `target_bridge`; teacher params have no grads; optimizer groups cover 91/91 trainable tensors.
- Fresh-model content-flow diagnostic: bridge output img_cos 0.89 → **0.03**; per-token cos(enc(full), enc(pos only)) 0.85 → **0.37**; pooled encoder img_cos 0.92 → 0.89 (pretrained ViT on untrained-bridge tokens).

### GPU smoke run (fresh, B=20, ~1.3 epochs, warmup LR) [M]
| step | match | cross | img_cos | resid/shared |
|---|---|---|---|---|
| ep1 s0 | 0.001 | -0.007 | 0.769 | 0.54 |
| ep1 s125 | 0.708 | 0.591 | 0.386 | 1.21 |
| ep2 s0 | 0.633 | 0.443 | 0.350 | 1.28 |
| ep2 s100 | 0.556 | 0.473 | 0.488 | 0.98 |
- Old run for comparison: img_cos 0.999, resid/shared 0.036, match−cross 0.01.
- Image-specificity *rises* during training instead of collapsing; predictions now fit their own image better than another's (gap 0.08–0.19).
- Var term ~16 (raw hinge ~0.65): image-level std still below 1, slowly falling. Inv cosine distance ~0.25–0.4.
- Caveat: only ~1.3 epochs, all in LR warmup; the old run collapsed over 30 epochs. The real test is a full run + probe.

### Next
1. Full 30-epoch V6 CUB pretraining + frozen probe (`--run_name v6`).
2. Supervised gate: `--eval_only --skip_ssl_ckpt --finetune` (QuadTree path, ImageNet blocks, no SSL).
3. Still unfixed: CUB fine-tune selects best epoch on the test set; broken auxiliary scripts (verify_modifications, finetune_fast, eval_knn, benchmark_label_efficiency, eval_benchmark_fast).

---

## 2026-10-14 — V6 full run (`--run_name v6`), mid-run check at epoch 12 [M]
| step | match | cross | img_cos | resid/shared | pos_gain | bridgeW L0/L1/L2/L3 |
|---|---|---|---|---|---|---|
| ep12 s225 | 0.728 | 0.081 | 0.096 | 2.49 | 0.055 | 20.45 / 17.73 / 16.40 / 15.86 |
| ep12 s250 | 0.734 | 0.149 | 0.108 | 2.38 | 0.055 | 20.53 / 17.76 / 16.41 / 15.86 |
- Losses ep12: Inv 6.2–7.3 (cos dist ~0.25–0.29), Var ~15.7 (raw hinge ~0.63, plateaued), Cov ~2.3.
- **No collapse:** match−cross gap ~0.6 (old run 0.01); img_cos ~0.1 (old 0.999).
- **Bridge is training** after warmup: L0 norm 16 → 20.5, L1 16 → 17.8 (I-8 now met). L3 unchanged — expected, only 16 tokens and small patches.
- `pos_gain` 0.10 → 0.055 [M]: the model is turning down position in the encoder input. **[I]** position adds little for the objective, or content is enough to locate tokens. Watch: if it → 0 the encoder sees no spatial information (predictor queries still carry raw positions).
- Var hinge plateau: image-level std in 2048-d expander space still < 1 with B=20. Not collapse; possible later tweak (smaller expander or lower gamma).
- Caveat: image-specific ≠ class-informative. Low img_cos could also reflect low-level cues (colour, brightness). Only the probe decides.
- **Epoch 22 check [M]:** match 0.70–0.76 vs cross 0.07–0.11; img_cos 0.075–0.079; resid/shared ~2.7; pos_gain 0.045 (still drifting down slowly); bridgeW L0 25.8, L1 20.0, L2 16.9. Inv mostly 5.7–7.0 with a one-step spike to 14.5 at step 240 **[I]** a harder split (likely fine→coarse: 76 context → 180 targets); not sustained. Var ~15.6 (plateau unchanged).

---

## 2026-10-14 — V6 full run result: collapse fixed, features not semantic [M]
- Frozen probe (30 ep SSL, `checkpoints/cub/v6/`): **top-1 4.35%**, macro P 4.04%, R 4.39%, F1 4.14%.
- vs collapsed run 0.90% (macro P 0.02%): predictions now spread across classes ⇒ no longer collapsed. But 4.35% ≈ the ~5% random-bridge floor ⇒ SSL produced *image-distinct* but not *class-informative* features.
- Canary at epoch 22: img_cos ~0.08, match−cross ~0.63. Lesson: anti-collapse metrics are necessary, not sufficient — they can't distinguish semantic features from low-level ones (colour, brightness, layout).

### Hypotheses for the semantic gap (ranked)
- **S1 [H, testing now]** ImageNet knowledge is unused: the bridge is random, so the pretrained blocks get out-of-distribution tokens; SSL is effectively from scratch on 6k images, which is known to give weak probes. Test: `diag_bridge_transfer.py` — bridge built from timm's trained 16×16 patch conv (quadtree patches resized to 16×16, renormalised to timm's mean=std=0.5) + timm pos-embed sampled at patch centres; frozen probe with no SSL, vs random bridge and vs timm@224.
- **S2 [H]** The pretext task is solvable with low-level cues: student and teacher see the *same* augmented image, and coarse/fine tokens of one image share colour/texture statistics; nothing forces abstraction. I-JEPA counters this with large block masks and 1.2M images.
- **S3 [H]** Readout mismatch: encoder trained on 76/180-token subsets, probed on all 256 tokens with mean pooling.
- Note: the pipeline normalises with ImageNet mean/std, but `vit_base_patch16_224` (augreg2_in21k_ft_in1k) expects mean=std=0.5; also affects `extract_timm_features`'s ceiling slightly.

### Result: S1 confirmed — the random bridge was wasting the ImageNet blocks [M]
`diag_bridge_transfer.py`, frozen probe (50 ep), CUB-200, **no SSL**, log `checkpoints/cub/diag_transfer_run.log`:
| Variant | Top-1 | Macro-F1 |
|---|---|---|
| random: ImageNet blocks + V6 random bridge | 5.26% | 4.35% |
| **timm: ImageNet blocks + bridge from timm's trained patch conv + pos-embed** | **56.77%** | **56.56%** |
| timm224: timm's own model, 224px centre crop, CLS readout (reference) | 85.71% | 85.63% |
- Initialising the bridge from timm lifts the QuadTree path from floor to 56.8% **with zero training** (+51.5 points). 30 epochs of V6 SSL from a random bridge reached only 4.35%.
- Remaining gap to timm224: 28.9 points. Candidate causes, not yet separated **[H]**: (a) readout — ours is mean of last-4 layers with no CLS token vs timm's CLS + final norm; (b) resampling — 64px patches downsampled 4× to 16px, 8px upsampled 2×; (c) scale — 504px input makes objects ~2.25× larger per 16px than at 224; (d) tokens covering 64px areas are out-of-distribution for blocks trained on 16px tokens.
- timm224 used ImageNet normalisation (mismatch with this model's mean=std=0.5) and still scored 85.7%, so the ceiling may be slightly higher.
- Implication for the paper: the key comparison is now **timm-initialised QuadTree path with vs without QuadTree-JEPA SSL**. SSL must beat 56.8% to claim anything.

---

## 2026-10-14 — V7: timm-initialised bridge built in

### Changes
- `ZAxisFusionBridge.init_from_timm(timm_model, image_size)`: folds *un-normalise (ImageNet mean/std) → timm normalise (mean=std=0.5) → bilinear resize s×s→16×16 (antialiased when shrinking) → timm's trained 16×16 conv* into each level's existing `Linear` (all four steps are linear). Position: timm's 14×14 pos-embed grid as a learnable `pos_grid`, sampled at patch centres with `grid_sample`. `content_norm` → Identity, `scale_embed` → 0, `pos_gain` → 1.
- `QuadtreeJEPA.init_bridge_from_timm(model_name)` also re-syncs the teacher's EMA bridge.
- `ssl_param_groups(..., bridge_lr=)`: bridge gets its own LR; with timm init it gets the backbone LR (2e-5) so SSL can't wash out the inherited embedding. `pos_grid` gets no weight decay.
- CUB: `--bridge_init {timm,random}` (default timm); default `--run_name` now `v7`. Checkpoints from a timm-init run need `--bridge_init timm` to load (state dict has `pos_grid`, no `content_norm` params).
- Plant pipeline NOT yet switched to timm init.

### Verified [M]
- Folded bridge vs the reference resize-then-conv bridge in `diag_bridge_transfer.py`: max |diff| 1.2–1.5e-6 over 3 random images (token RMS 0.169) — exact up to float error.
- Pending: epoch-0 frozen probe through the real pipeline (`--eval_only --run_name v7_epoch0`, expect ≈56.8%); readout controls `grid224`, `grid504`.

### Readout controls + epoch-0 pipeline probe [M]
Frozen probe, CUB-200, no SSL (`checkpoints/cub/diag_readout_run.log`, `checkpoints/cub/v7_epoch0_probe.log`):
| Variant | Tokens | Top-1 | Step cost |
|---|---|---|---|
| timm224 — timm model, CLS readout | 196 | 85.71% | — |
| grid224 — uniform 16px grid, our ViT + mean-last-4 readout | 196 | 73.11% | readout: −12.6 |
| grid504 — uniform 16px grid at 504px, our readout | 961 | 69.07% | 224→504 scale (and squash vs centre-crop): −4.0 |
| timm — QuadTree path, timm bridge, 504px | 256 | 56.77% | quadtree tokens: −12.3 |
| v7 pipeline epoch 0 (`--eval_only --run_name v7_epoch0`) | 256 | 55.70% | same model as `timm` |

- Pipeline reproduces the diagnostic within ~1 pt (55.70 vs 56.77). Bridge is identical to 1e-6, so the gap is **[I]** probe randomness (diagnostic seeds the probe, pipeline does not) ⇒ probe noise is ~±1 pt. SSL gains under ~2 pts are not distinguishable without multiple seeds.
- **Readout costs 12.6 pts [M]:** our ViT has no CLS token, so timm's trained CLS pathway is unused; mean-of-last-4 is a weaker readout for this model. Candidate fix: prepend timm's cls token (+ pos[0]) and read it out, or an attentive probe.
- **QuadTree vs uniform at 504px costs 12.3 pts [M], but the comparison is not budget-matched:** 256 quadtree tokens vs 961 uniform tokens. The paper-relevant control is a uniform grid with the SAME 256-token budget (16×16 grid of 32px patches through the same bridge). Not yet run.
- SSL success criterion for the V7 run: probe clearly above ~55.7–56.8% (> ~58%).

---

## 2026-10-14 — V7 SSL run (`--run_name v7`, timm bridge), epoch 1 [M]
- Step 0: img_cos 0.416, resid/shared 1.17, pos_gain 1.0, bridgeW L0/L1/L2/L3 = 1.18 / 2.32 / 5.43 / 7.02 (timm-folded norms — the new reference; L0 is small because 64→16 downsampling averages 16 pixels per weight).
- Steps 25–100: match 0.34→0.44 with cross only ~0.006–0.009 below; img_cos 0.43–0.45; resid/shared ~1.1; Inv 24.8→~13.8 (cos dist ~0.55); Var 18.3→16.2; bridgeW unchanged (warmup, bridge LR 2e-5 × 0.1).
- **[I]** As in V6, the predictor learns the shared component first; V6's gap opened after ~100–125 steps. Check the gap by epochs 2–3.
- **Epoch 5 [M]:** match 0.54–0.61 vs cross 0.21–0.26 (gap ~0.32–0.35); img_cos 0.43 → 0.16–0.21; resid/shared ~1.8–2.0; bridgeW L0 1.18→1.29 (+9%), L1 2.32→2.37, L2/L3 unchanged; pos_gain 1.002; Inv ~10–12.6 (cos dist ~0.4–0.5); Var ~15.7.
- **[H]** Falling img_cos from a semantic starting point is ambiguous: it could be useful specialisation or drift away from ImageNet semantics toward low-level cues (V6 lesson: dispersion ≠ semantics). Decision: probe the epoch-5 checkpoint mid-run, in a separate folder (`v7_ep5`) so its feature caches can't contaminate the v7 final probe. If below the 55.7% epoch-0 baseline, SSL is hurting → stop early.

### V7 epoch-5 mid-run probe: SSL works [M]
- Checkpoint `v7/jepa_cub_epoch5.pt` (verified: epoch=5, timm-init keys present), probed in separate folder `v7_ep5` via the identical `--eval_only` pipeline used for the epoch-0 baseline.
- **Top-1 78.91%**, macro P 79.15%, R 79.08%, F1 78.79%. Epoch-0 baseline (same code, timm-init weights before SSL): 55.70%. **+23.2 pts from 5 epochs of QuadTree-JEPA SSL.**
- Leakage checks: SSL uses the CUB train split only (`is_train=True`, no labels); probe trains on train features, evaluated once on test; features freshly extracted.
- Context: above our-readout uniform grids (grid224 73.11%, grid504 69.07%), below timm224 with CLS readout (85.71%).
- **[H]** The gain is largely SSL *adapting* the encoder to quadtree tokens (64px/8px tokens and the multi-scale mix are out-of-distribution for the ImageNet blocks) and making the mean-pooled readout informative. If so, a uniform grid given the SAME SSL may gain similarly — the key ablation for any claim about the quadtree itself.
- Still needed before any paper claim: (1) final epoch-30 probe (could peak earlier); (2) seeded probes ×3 for error bars; (3) budget-matched control: uniform 256-token grid (32px patches) with identical SSL; (4) note backbone is ImageNet-21k-pretrained (`augreg2_in21k_ft_in1k`).

---

## 2026-10-14 — Budget-matched control built (`--tokenizer uniform`)
- `UniformTokenizer`: 504px → pad 512 → 16×16 grid of 32px patches = 256 tokens, all level 1; same output format, so bridge (timm-folded level-1 Linear: 32→16 resize + conv), encoder, readout are shared unchanged. `QuadtreeJEPA(tokenizer='uniform')` sets `level_ids` to all 1 and forces the random 180/76 split (no scale hierarchy for cross-scale masking).
- `--random_split_only`: ablation flag disabling cross-scale masking for the quadtree, since the uniform control can only use random splits — separates "tokenizer" from "masking policy".
- CPU tests [M]: uniform patch 17 equals the pixel crop at (32, 32) with matching position; uniform runs use t_len 76 every step; quadtree default unchanged (mix of 76 and 180); classifier and feature extraction work for both.
- Edits made while the v7 run was in progress; the running process imported the modules at start-up (num_workers 0), so it is unaffected.

### Planned comparison (all CUB, timm bridge, same objective, 30 ep, frozen probe)
| Run | Tokenizer | Masking | Epoch 0 | Final |
|---|---|---|---|---|
| v7 | quadtree | cross-scale + random | 55.70% | pending (ep5: 78.91%) |
| v7_uniform | uniform 32px | random | pending | pending |
| v7_randsplit (optional) | quadtree | random | 55.70% | pending |

---

## 2026-10-14 — V7 30-epoch result: peaks early, then drifts [M]
- Final frozen probe (epoch 30, `checkpoints/cub/v7`): **top-1 72.16%**, macro P 72.66%, R 72.37%, F1 72.13%. Epoch 5: 78.91%. Epoch 0: 55.70%.
- Per-epoch log (`v7_pretrain.log`, UTF-16): Inv falls monotonically 14.5 → 5.9; **img_cos 0.17–0.19 over epochs 7–15, then rises to 0.41 by epoch 30**; resid/shared 1.95 → 1.13; Var flat ~15.6 all run (image-level expander std stuck at ~0.37 vs target 1); bridgeW L0 1.18 → ~1.8, L2 ~5.5 (stable).
- **[I]** Pretext keeps improving while downstream quality falls after an early peak: the objective rewards something other than class semantics late in training (gradual homogenisation, not collapse). The variance hinge is saturated at a constant value and does not resist it.
- Methodology warning: picking the epoch-5 checkpoint *because* its test probe is best would be test-set selection. Checkpoint selection needs a validation split carved from the train set.
- Running: probes of epochs 10/15/20/25 to locate the peak.

### Probe curve + honest checkpoint selection [M]
Test probe (single unseeded run each; `checkpoints/cub/v7_ep*_probe.log`): ep0 55.70 · ep5 78.91 · **ep10 79.88** · ep15 77.01 · ep20 75.30 · ep25 73.39 · ep30 72.16.
- Peak at epoch 10 (= end of warmup / LR peak), then ~1.5 pts lost per 5 epochs *while LR decays* ⇒ the decline tracks training duration past the peak (and rising img_cos), not high LR.

Validation selection (`select_epoch_val.py`): stratified 80/20 split of the cached TRAIN features (4794 / 1200, fixed seed, same split for all checkpoints), 3 probe seeds:
| ep0 | ep5 | **ep10** | ep15 | ep20 | ep25 | ep30 |
|---|---|---|---|---|---|---|
| 56.83±0.30 | 79.03±0.34 | **80.28±0.84** | 76.92±0.36 | 75.72±1.19 | 72.92±0.43 | 71.47±0.25 |
- Validation independently selects epoch 10; the val curve mirrors the test curve.

Seeded test probes (3 seeds, mean ± std):
| Checkpoint | Test top-1 |
|---|---|
| ep0, timm bridge, no SSL | 56.98 ± 0.38 |
| **ep10, val-selected** | **80.01 ± 0.45** |
| ep30, end of schedule | 72.29 ± 0.17 |
- **Reportable result: QuadTree-JEPA SSL lifts the frozen CUB-200 probe from 56.98 ± 0.38 to 80.01 ± 0.45 (+23.0), checkpoint chosen on a train-derived validation split.**
- Caveats for the paper: val images were seen (unlabelled) during SSL, test images were not; backbone is ImageNet-21k-pretrained; uniform-grid budget-matched control not yet run.
- Next recipe question: the schedule is 3× too long. Candidate V8: ~10–12 epochs (shorter warmup, cosine to 0), selection on val.

---

## 2026-10-14 — Literature reference points for CUB-200-2011 (web-checked, verify against PDFs before citing)
**Frozen features (linear evaluation):** DINOv2 (arXiv 2304.07193, Table 8, CUB column; extraction garbled — check row alignment in the PDF): ViT-S/14 ~88.1, ViT-B/14 ~89.6, ViT-L/14 ~90.5, ViT-g/14 ~91.6; OpenCLIP ViT-G/14 ~89.9. Pretrained on 142M curated images.
**End-to-end fine-tuned:** TransFG (arXiv 2103.07976): ViT-B/16 baseline 90.3, TransFG 91.7 (448px, overlapping 16px patches with stride 12, ImageNet-21k init). Other papers report the ViT-B/16 baseline at 89.8–90.8 (FFVT 2107.02341, ViT-FOD 2203.12816, SIM-Trans 2208.14607 → 91.8). Figures ~92–93 exist but often with extra data or different protocols.
**Ours (measured):** timm ViT-B/16 in21k frozen CLS probe 85.71; QuadTree-JEPA V7 val-selected 80.01 ± 0.45.
- Protocol caveat: our "linear probe" (`evaluate_frozen_probe`) is a 2-layer MLP (LN → 512 → GELU → Dropout → 200), not a linear classifier. For paper comparability, also report a true linear probe and kNN.

---

## 2026-10-14 — Ceiling estimate for 256 quadtree tokens (reasoning, not results) [H]
- **Effective resolution argument:** with timm folding, every token is a 16×16 embedding. L1 (160 tokens, 32px at 504) is downsampled 2× ⇒ ~252px effective, about the same detail as uniform 16px tokens at 224. L2 (60 tokens, native 16px at 504) carries 2.25× the detail of 224px tokens; L3 (16 tokens, 8px) more still; L0 (20 tokens, 64px→16) is coarse background. So most of the image is seen at ~224–252px-equivalent detail, plus ~76 high-detail tokens where the selection puts them.
- ⇒ Natural anchor: uniform 196 tokens at 224 (timm CLS frozen probe 85.71, measured). The quadtree can exceed it only if the 76 high-detail tokens land on discriminative bird parts. Pixel-variance selection may pick background texture (foliage, bark) instead — the uniform-256 control and an attention-guided selection test this.
- Estimated reachable ranges (ViT-B/16 in21k backbone): frozen probe ~83–87% with the readout fixed; end-to-end fine-tuned ~87–91%. Exceeding ~92% is unlikely without a stronger backbone or extra data.
- Compute vs 448px uniform ViT-B/16 (784 tokens): ~3× fewer linear-layer FLOPs, ~9× fewer attention pairs; vs TransFG (~1,369 tokens) ~5× and ~28×.
- Biggest ceiling-raising lever: a stronger backbone. DINOv2 ViT-B/14 frozen CUB ~89.6 at uniform 224 (literature); the bridge fold works for any patch size.

---

## 2026-10-14 — Avoiding the 16×16 patch bottleneck: options
- Measured counterpoint [M]: native 16px tokens everywhere at 504px (grid504, 961 tokens) gave a LOWER frozen probe (69.07%) than 224px (grid224, 73.11%). Frozen pretrained blocks are tuned to object scale and token statistics at 224; more native detail alone does not help without adaptation. (Fine-tuned literature shows the opposite at higher res: TransFG 448px > 224px.)
- The fold resize is only the *initialisation*: each level's Linear sees the full s×s×3 patch and can learn detail (bridge L0 norm grew +53% during v7). The fixed limit is 768 numbers per token.
- Available in installed timm 1.0.29 [M]: FlexiViT pretrained models (`flexivit_base.1000ep_in21k`, `flexivit_base.300ep_in21k`, `flexivit_base.1200ep_in1k`, small/large variants) — trained with randomised patch sizes, so the blocks expect tokens from many patch sizes; and `timm.layers.resample_patch_embed` (FlexiViT pseudo-inverse "PI-resize" of patch-embedding weights).
- Candidate experiments (epoch-0 frozen probe each, ~7 min): (A) PI-resize init vs current input-resize fold, same backbone; (B) FlexiViT-B in21k backbone with per-level PI-resized embeddings; (C) per-level bridge LR (higher for L0/L1, whose weights are approximations; low for native L2).

---

## 2026-10-14 — Positioning: closest prior work (web-checked)
- **Quadformer** — Ronen, Levy, Golbert, "Vision Transformers with Mixed-Resolution Tokenization", CVPR 2023 Workshops (arXiv 2304.00287; code github.com/TomerRonen34/mixed-resolution-vit). Quadtree tokenization with a **saliency scorer**: small patches on important regions, large on background; vanilla ViT architecture; reports accuracy gains at a **fixed compute budget**. This is the nearest neighbour of QuadTree-JEPA's tokenizer — must be cited and differentiated; ideally compared (saliency vs our pixel-variance selection).
- **MSViT** — Havtorn, Royer, Blankevoort, Ehteshami Bejnordi, "MSViT: Dynamic Mixed-Scale Tokenization for Vision Transformers", ICCV 2023 Workshops. Learned gate picks the token scale per region; variable token count.
- **FlexiViT** (Beyer et al., CVPR 2023): patch-size-randomised training; PI-resize of patch embeddings.
- Implication: "quadtree / mixed-resolution tokens for ViTs at a fixed budget" is NOT novel on its own. Defensible deltas to establish experimentally: (1) self-supervised JEPA objective with cross-scale (coarse↔fine) latent prediction over mixed-resolution tokens; (2) zero-cost, scorer-free selection (pixel variance) — only a contribution if it competes with a saliency scorer; (3) fine-grained, label-scarce setting; (4) pretrained-embedding transfer to mixed-size patches.
- Comparability rule: backbone swaps are fine if every comparison row uses the same backbone + pretraining data, and the table states backbone, pretraining data, resolution and tokens/FLOPs.

### Quadformer results (from ar5iv HTML of arXiv 2304.00287; verify against the PDF before citing)
- Setting: **ImageNet-1K only**, supervised. ViT-B/L fine-tuned from ImageNet-21K→1K weights (70 / 20 epochs); ViT-S (DeiT-S) from scratch (310 epochs). **No fine-grained datasets, no self-supervised training.**
- Scorers: feature-based (ShuffleNetV2×0.5, 342K params), **pixel-blur** (MSE vs blurred patch — scorer-free, the closest analogue to our pixel variance), Grad-CAM oracle (label-aware upper bound, not usable at test time).
- ViT-B top-1 by #patches (vanilla / feature-based / pixel-blur / oracle): 64: 80.78 / 81.52 / 80.78 / 84.76 · 100: 82.31 / 83.05 / 82.57 / 85.40 · 121: 82.71 / 83.50 / 83.06 / 85.67 · 196: 84.07 / 84.38 / 84.23 / 85.25.
- ViT-S at 64 patches: 74.55 / 76.53 / 74.97. ViT-L at 64: 82.00 / 82.88 / 81.66.
- Headline: up to +0.79 (ViT-B) / +0.88 (ViT-L) / +1.98 (ViT-S) points at matched patches; gains shrink as the budget grows.
- Takeaways: (1) a scorer-free pixel criterion gains ~0–0.35 pts on ViT-B and sometimes loses (ViT-L, 64 patches) ⇒ our pixel-variance selection may behave similarly; the uniform-256 control is essential. (2) The Grad-CAM oracle gains ~+4 pts at 64 patches ⇒ *where* tokens go matters a lot; selection quality is the lever. (3) Open niches they did not cover: fine-grained datasets, label-scarce settings, SSL objectives over mixed-resolution tokens.

### Quadformer method details and what transfers (ar5iv; verify before citing)
- Embedding: every patch resized to the base size, flattened, one **shared** linear embedding — same idea as our timm fold (which additionally gets per-level Linears that can adapt).
- Position: 2D sin-cos at the **patch centre** on the finest grid; no scale embedding.
- Budget: **greedy global splitting** — repeatedly split the highest-scoring splittable patch until the count reaches L (counts 16 + 3k). Per-level counts vary per image. Ours uses fixed per-level quotas (20/160/60/16) — every image gets exactly 16 finest tokens regardless of content.
- Feature scorer: frozen ImageNet ShuffleNetV2×0.5 (342K params); score = MSE between features of the image and of a blurred image, pooled over each patch region. Pixel-blur: MSE(p, upsample(downsample(p))).
- Recipe (supervised): ViT-B 60 ep, batch 400, LR 5e-5, AdamW wd 0.025, DropPath 0.1, AutoAugment, mixup 0.8, CutMix 1.0, label smoothing 0.1, weight EMA 0.99996. Fixed budget per model; one model evaluated at other budgets for inference-time control.
- Limits they state: scorer overhead dominates small models; gains vanish near full patch count; ImageNet only.

Transferable ideas, ranked:
1. Configurable budget + greedy score-driven splitting (budget curves 64…256, the format this subfield reports). Keep a fixed-size coarse/fine split for batching by sorting each image's tokens by patch size and taking the 180 largest as "coarse".
2. Pluggable scorer: variance (ours) / pixel-blur (their baseline) / frozen ShuffleNetV2×0.5 feature-blur — cheap epoch-0 frozen-probe ablation on CUB.
3. Report #tokens, GMACs, throughput and runtime including tokenizer overhead (our tokenizer runs per image in a Python loop — measure it).
4. Their supervised recipe for our later fine-tuning stage (note AutoAugment-style photometric ops interact with pixel-based scorers; less so with a feature scorer).

---

## 2026-10-14 — Greedy score-driven tokenizer built (`adaptive_tokenizer.py`, `--tokenizer greedy`)
- `GreedyQuadtreeTokenizer(budget, max_patch=64, min_patch=16, rep=16, scorer)`: heap-based global greedy splitting of the highest-scoring splittable patch until `budget` tokens (64 roots + 3 per split). Scorers: `variance`, `pixelblur` (MSE(p, up(down(p, 16)))), `feature` (frozen torchvision ShuffleNetV2×0.5, feature-MSE vs blurred image pooled per patch; 341,792 params — matches Quadformer's 342K). Output ordered coarse→fine in the existing format; `train()` override keeps the scorer's BatchNorm frozen.
- Wiring: `QuadtreeJEPA(tokenizer='greedy', tokenizer_kwargs=...)`; `_sample_split` generalised to N tokens (coarse = first round(N·180/256)); `QuadtreeClassifier` now takes per-token level ids from positions (identical to the old buffer for the fixed-quota tokenizer — verified). CUB flags: `--tokenizer greedy --scorer {variance,pixelblur,feature} --token_budget N --min_patch {8,16}`.
- Tests [M]: exact budget (256 / 100); exact single coverage of the 512×512 padded image; coarse→fine order; patch/position alignment per level; fine tokens concentrate on a synthetic detailed region; full SSL step, classifier and feature extraction for all scorers; regression: fixed-quota tokenizer unchanged. CPU tokenizer time per image: variance ~20–27 ms, pixelblur ~25–43 ms, feature ~160–240 ms (GPU timing still to measure).

### Finding: the 8px level adds no pixel information under the timm-folded bridge [I]
- Every token is a 16×16 embedding, so a 16px patch is already embedded at full pixel resolution; four 8px tokens of the same region add tokens but no pixels (pixel-blur benefit exactly 0 — confirmed: pixelblur/feature with min_patch=8 never create 8px tokens).
- Variance with min_patch=8 spends 192 of 256 tokens on 8px patches in the synthetic test — variance keeps splitting busy regions past the point of usefulness.
- The fixed-quota tokenizer always spends 16 tokens on 8px patches (L3). Hence default `min_patch=16` for greedy.

### Next (after the uniform control finishes; GPU busy until then)
Epoch-0 frozen probes on CUB at 256 tokens: greedy × {variance, pixelblur, feature}, vs fixed-quota quadtree (55.70%) and uniform (pending). Best one → next SSL run.

---

## 2026-10-14 — Uniform-256 control: epoch-0 baseline [M]
- `--eval_only --tokenizer uniform --run_name v7_uniform_epoch0` (timm bridge, no SSL): single-run probe 56.40%.
- Seeded (3 seeds, cached features): **uniform 56.53 ± 0.20 vs fixed-quota quadtree 56.98 ± 0.38** ⇒ indistinguishable before SSL (difference 0.45, within noise). Consistent with Quadformer's pixel-blur result (~0 gain from a scorer-free pixel criterion on frozen/fine-tuned ImageNet ViTs).
- So any quadtree advantage must come from SSL (cross-scale masking, adaptation) or from a better scorer. The 30-epoch uniform SSL run (`v7_uniform`) decides the first.

---

## 2026-10-15 — Uniform-256 control, 30-epoch SSL run (`v7_uniform`) — result [M]
Same recipe as v7 (timm bridge, V6 objective, 30 ep, B=20); only difference: uniform 32px tokenizer, which forces the random token split (no cross-scale masking). Run by the agent overnight; log `v7_uniform_pretrain.log` (UTF-8).

Test probe per checkpoint (single run): ep5 75.94 · **ep10 77.32** · ep15 75.06 · ep20 71.63 · ep25 68.57 · ep30 67.73.
Validation (`select_epoch_val.py`, same split as v7, 3 seeds): ep0 54.22±0.51 · ep5 75.17±0.58 · **ep10 78.25±0.36** · ep15 75.58±0.33 · ep20 71.19±1.14 · ep25 67.83±1.42 · ep30 66.69±0.99 ⇒ selects epoch 10.

### QuadTree vs uniform, same recipe, same selection protocol (test top-1, 3 probe seeds)
| | Quadtree (v7) | Uniform (v7_uniform) | Δ |
|---|---|---|---|
| Epoch 0 (no SSL) | 56.98 ± 0.38 | 56.53 ± 0.20 | +0.45 (noise) |
| **Epoch 10 (val-selected)** | **80.01 ± 0.45** | **77.33 ± 0.17** | **+2.68** |
| Epoch 30 (end) | 72.29 ± 0.17 | 67.75 ± 0.62 | +4.54 |

- Equal before SSL, quadtree ahead after SSL ⇒ the quadtree advantage appears *through* self-supervised training.
- Confound: the quadtree run uses cross-scale + random masking; the uniform run can only use random masking. The +2.68 is tokenizer + masking policy jointly. `--random_split_only` (quadtree with random masking) would separate them.
- Uniform reaches a lower pretext loss (Inv 3.91 vs 5.86 at ep30) yet worse features ⇒ **[I]** the cross-scale task is harder and that difficulty is useful.
- Both runs peak at epoch 10 and decline; uniform declines more (−9.6 vs −7.7 from ep10 to ep30).
- Error bars cover probe noise only — one SSL seed per arm. A paper claim needs ≥2 SSL seeds per arm to estimate run-to-run variance.
- Ops note: early epochs ran 344–510 s with the GPU idle at sampling (0%, 22 W) while OneDrive sync was a top CPU process — the repo lives in OneDrive and writes ~870 MB checkpoints. Later epochs ran 250–310 s. Speed only; results unaffected.

---

## 2026-10-15 — Comparison targets: venues and CUB numbers (web-checked; verify in PDFs before citing)
Fine-grained, supervised fine-tuning on CUB-200-2011 (top-1):
- TransFG — AAAI 2022 (arXiv 2103.07976): 91.7; ViT-B/16 baseline 90.3 in its table. 448px, 16px patches, stride 12 ⇒ ~1,369 tokens.
- FFVT — BMVC 2021 (arXiv 2107.02341): ~91.6 (listed as unverified on SOTA Verified).
- RAMS-Trans — ACM MM 2021 (arXiv 2107.08192): CUB number not retrieved; read Table in PDF.
- SIM-Trans — ACM MM 2022, pp. 5853–5861 (arXiv 2208.14607): 91.8.
- IELT — "Fine-Grained Visual Classification via Internal Ensemble Learning Transformer": reported 91.8; independent reimplementation 91.27 (GWU blog). Venue not confirmed by search.
- HERBS — "Fine-grained Visual Classification with High-temperature Refinement and Background Suppression": reported 93.1; reimplementation 93.0. Venue not confirmed by search.
Mixed-resolution / token-efficiency (ImageNet, no CUB): Quadformer (CVPRW 2023), MSViT (ICCVW 2023), FlexiViT (CVPR 2023), TPS token pruning (CVPR 2023), "Which Tokens to Use?" (ICCVW 2023). TR-PTS (arXiv 2507.22872) shows token selection on CUB with ViT-B/16.
Frozen SSL features: DINOv2 ViT-B/14 ~89.6 on CUB (linear) — note DINOv2 at 224px with patch 14 uses 256 tokens, the same budget as ours.

---

## 2026-10-15 — DINOv2 backbone compatibility check [M]
timm 1.0.29 has `vit_base_patch14_dinov2.lvd142m` (and a 4-register variant). Compared state-dict structure with our `vit_pytorch/vit.py`:
- **LayerScale:** DINOv2 blocks have `ls1.gamma` / `ls2.gamma` (learned per-channel scales on each residual branch); our ViT has none. `load_pretrained_vit_weights` maps keys by name with `strict=False` and ignores the result ⇒ a DINOv2 load would **not crash but would silently drop LayerScale**, changing every block's output. Must add LayerScale to vit.py and make the loader assert that every source block tensor was mapped.
- **LayerNorm eps:** timm ViTs (both current and DINOv2) use 1e-6; ours uses 1e-5 — a small existing mismatch with the current backbone too.
- Patch 14 and a 37×37 pos grid (518px): the bridge fold (`init_from_timm`) and pos-grid sampling are already patch-size and grid-size generic. DINOv2 uses ImageNet mean/std (read from pretrained_cfg, so the fold handles it).
- DINOv2 at 224px/patch 14 = 256 tokens, the same budget as ours. Its published linear probe reads CLS + mean patch tokens; ours reads mean-of-last-4 only.
- Risk [H]: DINOv2 is already SSL-trained on 142M images; our 6k-image JEPA stage may improve or degrade it — measure with epoch-0 and val-selected probes.

---

## 2026-10-15 — Phase A (foundations) implemented
**A1 Fine-tuning protocol (`run_finetuning`)**: best epoch chosen by single-view accuracy on a stratified validation split of the train set (`--val_frac`, default 0.1 ⇒ 5394 train / 600 val, all 200 classes, fixed seed 1234, deterministic); the test set is evaluated exactly once on the best-validation checkpoint, reported single-view and 10-view TTA. Previously the best epoch was chosen by 10-view TEST accuracy each epoch (test-set selection). New `--ft_warmup_epochs`. `stratified_val_split()` helper (same procedure as `select_epoch_val.py`).
**A2 Readout (`extract_features_batch(readout=)`, `--readout {mean4,cls,cls+mean4}`)**: `init_bridge_from_timm` now stores timm's `cls_token + pos_embed[:, :1]` as `QuadtreeJEPA.cls_token` (feature extraction only; not used by SSL). `cls` = final-layer CLS output; `cls+mean4` = CLS ⊕ mean-of-last-4 patch readout (1536-d, DINOv2-style). Probe head sized from the feature dim; separate cache files per readout. Default `mean4` keeps all earlier numbers reproducible.
**A3 DINOv2-ready ViT (`vit_pytorch/vit.py`)**: optional `LayerScale` (`layer_scale_init`), configurable `norm_eps`, `vit_kwargs_from_timm(name)`; `load_pretrained_vit_weights` maps LayerScale and now **raises** if any source block/norm tensor is unmapped or any destination tensor is unloaded. CUB: LayerScale set automatically from the checkpoint; `--match_norm_eps` opt-in (default off so v7-era checkpoints evaluate identically).
**A4 Schedule**: `--warmup_epochs` (SSL, default 10) and `--ckpt_every` (default 5).
**Robustness**: fine-tuning prints made ASCII; `sys.stdout.reconfigure(errors="replace")` so a non-ASCII character can't crash a run on a cp1252 console (cause of the old 100-epoch log crash).

### Tests [M]
- Loader equivalence: our ViT vs timm's own blocks + norm on random tokens — max |diff| = **0.00** for `vit_base_patch16_224` and for `vit_base_patch14_dinov2.lvd142m` (with LayerScale, eps matched).
- Fail-loud: loading DINOv2 into a ViT without LayerScale raises, naming the 24 unmapped `ls*.gamma` tensors.
- Readouts produce (B,768) / (B,768) / (B,1536), finite; split sizes/determinism as above; fine-tuning flow end to end on dummy data (val selection, single test evaluation, checkpoint saved to a temp dir).
- Pending: CLS readouts on the real v7 epoch-10 checkpoint (running).

### A2 result: CLS readout on the v7 epoch-10 checkpoint (no retraining) [M]
| Readout | Validation (choose) | Test (report) |
|---|---|---|
| mean4 (previous default) | 80.28 ± 0.84 | 80.01 ± 0.45 |
| **cls** | **85.28 ± 0.51** | **83.91 ± 0.24** |
| cls+mean4 (1536-d) | 84.11 ± 1.21 | 83.69 ± 0.20 |
- Validation selects `cls`; test agrees. **+3.9 test points from the readout alone.** QuadTree-JEPA frozen probe is now 83.91, vs timm's own 224px CLS probe 85.71 (uniform 196 tokens).
- The CLS token was never trained during SSL (timm's original token + pos[0]); training it, or adding it to the SSL sequence, may help further [H].
- The uniform-256 control must be re-probed with `cls` before the +2.68 QuadTree-vs-uniform comparison is quoted under the new readout.

---

## 2026-10-15 — Phase B results: CLS readout changes the picture [M]
All frozen probe, CUB-200, 256 tokens (except where stated), `--readout cls`, 3 probe seeds; validation = 20% of train; logs `checkpoints/cub/phase_b_logs/`, summary `phase_b_summary.py`.
| Backbone | Tokenizer | Training | Validation | Test |
|---|---|---|---|---|
| ViT-B in21k | fixed-quota quadtree | none | 81.75 ± 0.44 | 81.95 ± 0.28 |
| ViT-B in21k | **uniform 32px** | none | **84.92 ± 0.30** | **84.77 ± 0.19** |
| ViT-B in21k | greedy variance | none | 80.11 ± 0.27 | 79.62 ± 0.10 |
| ViT-B in21k | greedy pixel-blur | none | 80.89 ± 0.39 | 81.14 ± 0.22 |
| ViT-B in21k | greedy feature scorer | none | 80.97 ± 0.10 | 82.24 ± 0.15 |
| ViT-B in21k | fixed-quota quadtree | SSL ep10 (v7) | 85.28 ± 0.51 | 83.91 ± 0.24 |
| ViT-B in21k | uniform 32px | SSL ep10 (v7u) | 85.64 ± 0.21 | 83.27 ± 0.21 |
| DINOv2-B | fixed-quota quadtree | none | 88.78 ± 0.10 | 88.13 ± 0.10 |
| DINOv2-B | **uniform 32px** | none | **89.47 ± 0.10** | **89.26 ± 0.15** |
| DINOv2-B | own model, 224px, 14px patches (256 tok) | none | 90.03 ± 0.35 | 90.25 ± 0.24 |

### Conclusions
1. **Correction to the headline:** the "+23 pts from SSL" (56.98 → 80.01) was measured with the weak mean4 readout. With the CLS readout the SSL gain is **+1.96 for quadtree (81.95 → 83.91)** and **−1.50 for uniform (84.77 → 83.27)** on test. Most of the earlier gain was SSL compensating for a poor readout. Retract the +23 framing.
2. **Frozen, untrained, mixed-resolution tokens are worse than uniform tokens at the same budget** on both backbones (ViT-B: −2.8 fixed-quota, −2.5 best greedy; DINOv2: −1.1). [I] Mixed-size tokens are out-of-distribution for frozen blocks pretrained on uniform patches; uniform 32px→16 tokens look like a ~252px uniform grid, close to pretraining.
3. **Scorer ranking** matches Quadformer: feature > pixel-blur > variance (greedy). Fixed-quota quadtree ≈ greedy feature.
4. **DINOv2 is the stronger backbone** (+6 to +7 pts for every tokenizer). DINOv2 targets: uniform-256 89.26, own model 90.25.
5. **Methodology caveat:** validation images were in the SSL training set (unlabelled). After SSL, validation is optimistic relative to test (uniform SSL: val +0.7, test −1.5). Future SSL runs should exclude the validation split.
6. Quadformer's gains were reported **after supervised fine-tuning** (60 epochs), where the blocks adapt to mixed-resolution tokens. Frozen probes structurally favour uniform tokens. ⇒ The decisive experiment is fine-tuning: uniform vs quadtree vs greedy-feature at 256 tokens.

---

## 2026-10-15 — Phase C prep: three fine-tuning bugs found and fixed [M]
Symptom: DINOv2 fine-tuning stayed at chance (val 0.5%, loss ≈ ln 200) after a full epoch — also the likely cause of the September 4.42% fine-tune.
Diagnosed with small controlled tests (scratchpad diag_ft*.py), DINOv2-B, uniform tokenizer:
1. **Attentive pooler readout learns too slowly.** Frozen backbone, 150 steps on 600 images: pooler+head 1% train acc; linear on CLS 100%. The pooler's near-zero initial query ⇒ ~uniform attention ⇒ patch averaging. **Fix:** `QuadtreeClassifier(readout='auto')` uses the pretrained CLS token when present (`cls_token` fine-tuned too); pooler kept as an option.
2. **Dropout 0.1 breaks pretrained (DINOv2) features.** Frozen backbone in train mode, linear on CLS: dropout 0.1 → 5% train acc; dropout 0 → 100%; dropout 0 + drop_path 0.1 → 48% (fine). **Fix:** `--dropout` / `--drop_path` flags (defaults 0.1/0.1 for reproducibility); use `--dropout 0.0` for fine-tuning.
3. **Bridge LR far too large relative to its weights (the blocking bug).** Element RMS of timm-folded bridge weights: L0 2.8e-4, L1 1.1e-3, L2 4.4e-3, L3 1.2e-2 vs LR 5e-5 ⇒ Adam rewrote L0/L1 by tens of percent per step. Real pipeline, 150 steps: bridge LR 5e-5 → val 1.0%; bridge frozen → 64.3%; 1e-7 → 63.0%. **Fix:** `scale_relative_param_groups()` — per-tensor LR = base_lr × RMS(tensor) / RMS(top-block qkv), applied to the timm-initialised bridge and the CLS token in `_build_llrd_optimizer`.
- Result after fixes: 1-epoch dry run, DINOv2 uniform: **val 73.0%, test 71.8%** (was 0.5%).
- Speed: `--num_workers 4` + persistent workers removes data-loading stalls (0 workers: 60% of each step waiting on data). DINOv2 FT: uniform 0.28 s/step, quadtree 0.39 s/step (vs 0.67 / 0.79); peak memory 4.3–4.4 GB.
- Also added: `--patience` (early stopping on validation), `--final_tta` (10-view TTA now opt-in), `--skip_probe`, `dynamic_img_size` for timm reference models.

### Implications for earlier results [H — to re-test]
- **The SSL runs (v6/v7/v7_uniform) used dropout 0.1 in the context encoder and a bridge LR of 2e-5 (timm init) — both now known to damage pretrained features.** v7's L0 bridge norm drifted +53%, consistent with bug 3. The measured SSL effects (+1.96 quadtree / −1.50 uniform under the CLS readout) may be artefacts of these bugs. SSL should be re-run with dropout 0 and scale-relative bridge LRs before concluding anything about SSL.
- The Phase B frozen probes are unaffected (eval mode, no training).

---

## 2026-10-15 — Phase C results: DINOv2-B fine-tuning, uniform vs fixed-quota quadtree (256 tokens) [M]
Recipe (both): `--eval_only --finetune --skip_probe`, DINOv2-B (`--match_norm_eps`), CLS classifier readout, dropout 0 / drop_path 0.1, LLRD + scale-relative bridge LRs, mixup 0.2, label smoothing 0.05, 15 epochs (2 warmup, cosine), early stopping patience 4, batch 20, 4 workers; best epoch by validation (600 train images); test once, single view. Logs `c1_dino_uniform_ft.log`, `c2_dino_quadtree_ft.log`.
| Run | Best val epoch | Val acc | Test top-1 | Test macro-F1 | Epochs run | s/epoch |
|---|---|---|---|---|---|---|
| C1 uniform 32px | 14 | 90.00 | **89.09** | 89.04 | 15 | ~74 (first 484) |
| C2 fixed-quota quadtree | 4 | 86.50 | **83.71** | 82.86 | 8 (early stop) | ~105 |
- Val curves: C1 73.5→86.0 (ep4), dips at ep5/7, then climbs to 90.0 in the cosine tail (ep9–14). C2 71.5→86.5 (ep4), flat ~85–86 for ep5–8, stopped at ep8.
- **Confound:** patience 4 stopped C2 before the LR-decay tail where C1 gained ~1.5–2 val points. Equal-budget comparison needs C2 rerun for all 15 epochs (`--patience 0`). C1's best epoch was 14 of 15 ⇒ also still improving; both may benefit from a longer schedule.
- Even allowing for the tail, C2 is ~3.5 val points below C1 at comparable epochs (ep4: 86.5 vs 86.0 similar; C1 pulls ahead later). Test gap 5.4 pts.
- Fine-tuned C1 (89.09) is still slightly BELOW the frozen DINOv2 uniform CLS probe (89.26) and DINOv2's own 224px probe (90.25) ⇒ the fine-tuning recipe is not yet extracting extra performance (short schedule, small backbone LR, mixup).
- Context: Quadformer's gains shrink as the token budget grows (ViT-B: +0.74 at 64 patches → +0.31 at 196). At 504px, 256 tokens may already be a generous budget for CUB; mixed-resolution tokens are most likely to help at tight budgets (64–121 tokens). [H]

### Option A: C2 rerun for all 15 epochs (`--patience 0`, `c2b_dino_quadtree_ft_full`) [M]
- Val per epoch: 69.0, 83.3, 84.0, 84.3, 86.2, 86.5, 87.7, 89.2, 88.7, 89.2, 89.7, 89.0, 89.2, **90.17 (ep14)**, 90.0.
- **Test top-1 89.20%, macro-F1 89.19%** (single view, best-val epoch 14).
| DINOv2-B fine-tuned, 256 tokens, 15 epochs, same recipe | Best val | Test top-1 |
|---|---|---|
| C1 uniform 32px | 90.00 (ep14) | 89.09 |
| C2b fixed-quota quadtree | 90.17 (ep14) | 89.20 |
- **Tie** at 256 tokens after fine-tuning (+0.11 test, one run each — well within run-to-run noise). The first C2 (83.71) was an early-stopping artefact: patience 4 stopped it at epoch 8, before the cosine tail where both runs gain ~3 val points. Lesson: with a short cosine schedule, early stopping must not fire before the LR has decayed (use patience 0, or ≥ the remaining tail).
- Frozen probe favoured uniform by 1.1 pts (89.26 vs 88.13); fine-tuning closes the gap ⇒ consistent with mixed-size tokens being out-of-distribution until the blocks adapt.
- Cost: quadtree epochs ~102–137 s vs uniform ~74 s (per-image Python tokenizer) ⇒ at equal tokens the quadtree is ~40–80% slower in wall-clock training time on this machine. Any efficiency claim must count tokenizer time.
- Consistent with Quadformer: at a generous budget (256 tokens at 504px) mixed-resolution ≈ uniform. The open question is tight budgets (64–121 tokens).

---

## 2026-10-15 — Tight-budget experiment set-up (option C)
- `UniformTokenizer(grid=n)`: resize to 32n px, 32px patches ⇒ exactly n² tokens (uniform patches of ~504/n px); positions stored so the bridge samples the true patch centre (max error 3e-5 px). `grid=None` keeps the original pad-to-512 behaviour (verified identical). CLI: `--token_budget` now applies to uniform (must be square) and greedy (64 + 3k); budgets 64/100/121/169/196/256 work for both.
- Fine-tuning step time at 100 tokens (DINOv2-B, B=20, 4 workers) [M]: uniform 0.20 s, greedy pixel-blur 0.30 s, **greedy feature scorer 1.56 s** (scorer runs per image, unbatched — batching it is needed before using it for training). Peak memory ~3 GB.
- Running: C3 uniform-100 vs C4 greedy pixel-blur-100, same recipe as C1/C2b (15 epochs, patience 0).

### Tight budget result: 100 tokens, DINOv2-B fine-tuned (same recipe, 15 ep, patience 0) [M]
| Run | Best val (epoch) | Test top-1 | Test macro-F1 |
|---|---|---|---|
| C3 uniform 10×10 (~50px patches) | 87.50 (13) | **85.54** | 85.55 |
| C4 greedy pixel-blur, 100 tokens | 86.33 (12) | **84.47** | 84.42 |
- C4 val curve: 54.2, 74.2, 76.7, 78.2, 79.5, 80.3, 81.7, 81.8, 84.0, 84.2, 85.0, 86.3, 86.0, 86.3, 86.2 — trails uniform by ~1–2 points throughout.
- **Uniform wins by ~1.1 test points at 100 tokens** (single run each). Budget matters: 256 → 100 tokens costs uniform 3.6 pts (89.09 → 85.54).
- Consistent with Quadformer's pixel-blur scorer (≈0 or slightly negative). Pixel-based selection does not help on CUB, at either budget.
- [H] CUB backgrounds (foliage, bark, water) are high-frequency; pixel-detail scorers may spend fine tokens on background rather than the bird. Testable without training using CUB's bounding boxes (`bounding_boxes.txt`): fraction of fine tokens inside the bird box per scorer.

### Bird-focus diagnostic (`diag_bird_focus.py`, 500 test images, CUB bounding boxes) [M]
Mean bird-box area 34.4% of the image. Focus ratio = token density inside the box / outside (uniform ≈ 1).
| Tokenizer | Focus ratio | Tokens on bird | Finest tokens on bird |
|---|---|---|---|
| uniform 16×16 (256) | 0.95 | 33.4% | 33.4% |
| fixed-quota quadtree (256) | 1.44 | 43.0% | 69.6% |
| greedy variance (256) | 1.83 | 49.0% | 56.7% |
| greedy pixel-blur (256) | 1.69 | 47.0% | 57.6% |
| greedy feature (256) | **2.64** | 58.1% | 72.3% |
| greedy pixel-blur (100) | 1.38 | 41.9% | 56.4% |
| greedy feature (100) | **2.03** | 51.5% | **88.1%** |
- **Hypothesis refuted (mostly):** pixel scorers do NOT put their fine tokens on the background — every mixed-resolution tokenizer concentrates on the bird (focus 1.4–2.6×; finest tokens 57–88% on bird vs 34% by chance).
- Yet pixel-blur-100 (focus 1.38) still lost to uniform-100 by ~1.1 test points ⇒ moderate focus is not enough to outweigh the costs of mixed-size tokens (coarser background/context, unfamiliar token sizes).
- The feature scorer focuses far better (2.03–2.64×; 88% of finest tokens on the bird at 100 tokens) and is the one tokenizer not yet fine-tuned (too slow unbatched). It is the decisive remaining test of the tight-budget hypothesis.
- Caveat: the box is coarse — it includes some background around the bird.

### Test of the "similar colours = bird, varied colours = background" rule [M]
Scorer: chroma variance per patch (RGB minus luminance, i.e. colour variation ignoring brightness); "rule" splits LOW-variation patches first, "opposite" splits HIGH-variation first. Bird-box focus, 300 test images (bird area 34.9%):
| Tokenizer | Focus ratio | Tokens on bird | Finest tokens on bird |
|---|---|---|---|
| uniform (256) | 0.96 | 33.9% | 33.9% |
| rule: split similar colours (256) | **0.70** | 27.2% | **24.8%** |
| opposite: split varied colours (256) | 1.56 | 45.6% | 51.9% |
| rule: split similar colours (100) | **0.84** | 31.0% | **25.7%** |
| opposite: split varied colours (100) | 1.43 | 43.5% | 65.1% |
| greedy pixel-blur (100) | 1.40 | 42.9% | 57.2% |
| greedy feature (100) | **1.98** | 51.5% | **87.0%** |
- **Rule rejected:** it puts fine tokens on the background — worse than random (25% on bird vs 35% by chance). CUB backgrounds are often smooth (sky, water, shallow-depth-of-field blur), while plumage is patterned and the discriminative parts (eye-ring, bill, wing bars) are high-contrast. The opposite rule ≈ pixel-blur.
- Lesson: low-level pixel/colour statistics can't encode "objectness"; a learned/semantic signal (feature scorer 87%; DINOv2's own attention is a further option) is needed for strong focus.

---

## 2026-10-15 — Behavioural test suite (`robustness_suite.py`)
Question: does the fine-tuned model identify species from the bird (and which parts), or lean on background shortcuts? Top-1 alone can't tell.
- Masks: official **CUB-200-2011 Segmentations** (data.caltech.edu record 20097, CC-BY, 39.3 MB), MD5 verified `4d47ba1228eae64f2fa547c47bc65255`; extracted with tarfile `filter='data'` to `data/cub_200_2011/segmentations/` (11,788 soft masks, values 0–255 in steps of 51 ⇒ annotator agreement; bird = ≥128).
- Conditions (all 5,794 test images, built at original resolution then the normal eval transform): original · bird_only (background → dataset mean colour) · swapped_bg (bird pasted onto the largest bird-free strip of a different-species test image, stretched) · habitat_box (bird box blanked: scene only) · habitat_silhouette (silhouette blanked: scene + outline) · mask_{beak, eyes, crown, throat, breast_belly, wings, legs, tail} (square, side 20% of √box area, only images with that part visible) · ctrl_background (same-size square outside the box) · ctrl_bird (same-size square at a random bird pixel).
- Metrics: top-1, top-5, group accuracy (last word of class name), donor-species rate for swaps, paired drop vs original for masks.
- Pre-registered expectations for a "good" model: bird_only ≈ original; swapped_bg ≈ original with low donor rate; habitat_box low top-1 but group > chance; habitat_silhouette > habitat_box; mask_beak/eyes/crown drop > ctrl_bird > ctrl_background.
- Example grid checked visually (`plots/robustness_examples.png`): first swap version left a grey donor box — replaced with bird-free strip cropping; all conditions then looked correct.
- Running on C1 (uniform, 89.09) and C2b (quadtree, 89.20).

### Behavioural suite results — C1 uniform vs C2b quadtree (DINOv2-B fine-tuned, 256 tokens) [M]
Logs: `robustness_c1_uniform.log`, `robustness_c2b_quadtree.log`. 5,794 test images; part masks on images where the part is visible.
| Condition | Uniform top-1 | Quadtree top-1 | Notes |
|---|---|---|---|
| original | 89.09 | 89.20 | top-5 97.96 / 97.67; group 96.55 / 96.55 |
| bird_only | 87.83 (−1.26) | 88.07 (−1.13) | bird is sufficient for both |
| swapped_bg | 84.60 (−4.49) | 84.02 (−5.18) | donor-species rate 0.26% / 0.19% (chance 0.5%) |
| habitat_box | 6.01 (top-5 17.5, group 15.7) | 5.78 (top-5 18.3, group 16.7) | weak scene prior, ~12× chance |
| habitat_silhouette | 10.18 (group 19.6) | 10.91 (group 24.5) | outline adds info; quadtree uses it more at group level |
Paired drop vs original (pts):
| Mask | Uniform | Quadtree |
|---|---|---|
| crown/forehead | 6.58 | 7.22 |
| eyes | 6.40 | 6.88 |
| throat | 3.18 | 3.41 |
| beak | 2.56 | 3.67 |
| breast/belly | 1.55 | 2.38 |
| *random bird spot (ctrl)* | *1.12* | *1.45* |
| legs | 1.04 | 0.97 |
| wings | 0.71 | 1.05 |
| tail | 0.50 | 0.69 |
| *background spot (ctrl)* | *0.02* | *−0.02* |
Conclusions:
1. **Both models pass every pre-registered expectation:** bird alone suffices (−1.1 to −1.3); a misleading habitat lowers accuracy (−4.5 to −5.2) but never steers predictions toward the habitat's species (donor rate below chance); scene alone gives only a weak prior; silhouette adds information; head parts ≫ random bird spot ≫ background spot.
2. **The model identifies birds mainly by the head:** crown and eye regions (−6.4 to −7.2) dominate; single-square head masks (beak, throat) beat the random-bird control by 2–3×. Caveat: eyes/crown/breast-belly can mask two squares (two annotated points).
3. **Quadtree vs uniform:** no robustness advantage (swap −5.18 vs −4.49; within noise). Quadtree shows slightly larger drops for 7 of 8 parts and for the random-bird control (+0.2 to +1.1 pts) — consistent with denser tokens on the bird, but also confounded: a grey square is flat, so the quadtree tokenizer re-allocates tokens away from it. Differences are small relative to an estimated ~0.3–0.4 pt standard error and one training run per model.
4. The hypothesis "mixed-resolution tokens make the model less background-reliant" is **not supported**: both models are already strongly bird-driven.

---

## 2026-10-15 — V8 architecture improvements implemented (all optional; defaults reproduce earlier results)
Motivation: in "fold" mode a 64px patch is shrunk to one 14px patch (object scale 4.6× smaller) and its position is the centre point (no notion of the ~21 native patches it covers) — both out-of-distribution for a pretrained ViT.
1. **Merge embedding** (`--embed_mode merge`, `ZAxisFusionBridge.init_from_timm(embed_mode='merge')`): patch resized to k·p (k = round(s/p)), cut into k×k native sub-patches, each embedded with the UNCHANGED pretrained patch conv, averaged (token merge, cf. ToMe); position = mean of the pos-grid samples at the k×k sub-centres. One shared conv replaces 4 folded Linears: bridge 1.51M params vs 13.59M.
2. **Proportional attention** (`--prop_attn`): additive key bias log(token area in native patches) in every attention layer (ToMe); CLS/prefix tokens size 1. `ViT/Transformer/Attention.forward(..., attn_bias=)`; `size_bias()`; wired into SSL (student + teacher), feature extraction and the classifier.
3. **No-8px fixed-quota quadtree** (`--quadtree_min_patch 16`): 20/156/80 tokens of 64/32/16px.
4. **Batched scoring + attention-guided scorer** (`tokenize_images()`, `GreedyQuadtreeTokenizer.score_batch`, `--scorer attention`): glimpse = frozen `vit_base_patch14_reg4_dinov2.lvd142m` (registers ⇒ clean attention maps) at 224px; split priority = last-layer CLS→patch attention density (mean over heads), pooled per patch.
5. **Distillation** (`--distill_from <run> --distill_tokenizer/_budget/_embed_mode/_prop_attn --distill_alpha 0.5 --distill_temp 2`): KL to a frozen fine-tuned teacher's softened logits added to the mixup CE.
Also: positions are now (N, 4) [x, y, level, side] with true side in original px; uniform `native_side` option (patches keep ~original resolution for merge); `build_model()` refactor in the CUB script.

### Verification [M]
- Merge content vs hand computation with timm's DINOv2 patch embed: 64px patch = mean of 5×5 native embeds (max err 8e-8); 14px patch = timm patch embed (7e-7). Merged position (k=1) = centre sample; (64px) = mean of 25 sub-centre samples. Token sizes 20.9/5.22/1.31/0.33 for 64/32/16/8px.
- Attention bias: no bias ≡ zero bias (0.0); constant bias softmax-invariant (1e-6); size bias changes output.
- Regression: saved fine-tuned C1 / C2b re-scored through the refactored code: **89.09 / 89.20 — exact**.
- All new configs run end to end on GPU (classifier fwd/bwd, CLS features, SSL step, distillation run_finetuning).

### Placement diagnostic incl. head focus (300 test images; head box = visible beak/crown/forehead/eyes/nape/throat + 10% margin, 6.6% of the image) [M]
| Tokenizer | Focus | Tokens on bird | Finest on bird | Finest on head |
|---|---|---|---|---|
| uniform 10×10 (100) | 1.01 | 35.0% | 35.0% | 6.7% |
| quadtree fixed (256) | 1.45 | 43.7% | 72.3% | 21.5% |
| quadtree fixed min16 (256) | 1.41 | 43.1% | 63.6% | 15.2% |
| greedy pixel-blur (100) | 1.40 | 42.9% | 57.2% | 11.5% |
| greedy feature (100) | 1.98 | 51.5% | 87.0% | 52.6% |
| **greedy attention (100)** | **2.33** | 55.5% | **95.9%** | **63.2%** |
| greedy attention (256) | 4.60 | 71.2% | 85.5% | 25.9% |

### Fine-tuning step time at 100 tokens (DINOv2-B, B=20, 4 workers) [M]
uniform 0.28 s · pixel-blur 0.44 s · feature (batched; was 1.56) 0.53 s · attention 0.50 s (peak 3.5 GB).

### V8 gate, first attempt: proportional attention collapsed the frozen probe [M]
Frozen DINOv2 CLS probe (full data), `checkpoints/cub/v8_gate_logs/`:
| Run | Top-1 | Reference |
|---|---|---|
| g1 uniform-256 merge + prop_attn | **27.20** | uniform-256 fold 89.26 |
| g2 quadtree-min16-256 merge + prop_attn | 66.36 | quadtree-256 fold 88.13 |
| g3 uniform-100 merge + prop_attn | **7.92** | — |
| g4 attention-100 merge + prop_attn | crashed: Windows `PermissionError [WinError 5]` spawning a DataLoader worker (OS-level, not code) | — |
- Diagnosis [I]: the size bias gave CLS size 1 while every patch got +log(size): 32px tokens +1.65 (CLS self-attention weight ×~0.19), 50px tokens (uniform-100) +2.55 (×~0.08). Collapse grows with token size, as observed. ToMe's sizes are relative to unmerged tokens (size 1); here *every* token is "merged", which shifts the whole patch set against CLS.
- **Fix:** `size_bias` now centres log-sizes per image (mean patch log-size = 0); CLS keeps 0. Equal-size tokens ⇒ zero bias; only relative sizes matter.
- Running: subset ablation (1200/1200 images) separating merge vs centred prop_attn for uniform and quadtree.

### V8 gate results (frozen DINOv2 CLS probe, full data, 3 seeds) + subset ablation [M]
| Config | Tokens | Val | Test |
|---|---|---|---|
| uniform fold (ref) | 256 | 89.47 ± 0.10 | 89.26 ± 0.15 |
| quadtree fold (ref) | 256 | 88.78 ± 0.10 | 88.13 ± 0.10 |
| uniform fold | 100 | 85.08 ± 0.14 | **84.73 ± 0.19** |
| **greedy attention fold** | 100 | 86.83 ± 0.30 | **87.78 ± 0.06** |
| uniform merge + prop (uncentred) | 256 | 27.75 | 27.61 |
| quadtree-min16 merge + prop (uncentred) | 256 | 62.89 | 66.25 |
| uniform merge + prop (uncentred) | 100 | 6.19 | 7.46 |
Subset ablation (1200/1200, single probe; relative only): uniform-256 fold 83.58 · merge 65.83 · merge+prop(centred) 65.83 | quadtree-256 fold 79.58 · fold+prop(centred) 78.25 · merge 68.75 · merge+prop(centred) 67.42 | quadtree-min16 merge+prop(centred) 68.75.

Conclusions:
1. **Attention-guided placement beats uniform at 100 tokens by +3.05 test (+1.75 val)** — the first mixed-resolution win in the project, and in the frozen setting that favours uniform. 87.78 at 100 tokens is 1.5 pts below uniform-256 and above the 256-token fixed-quota quadtree.
2. **Merge embedding refuted.** The patch embedding is linear, so averaging the embeddings of k×k sub-patches ≡ embedding the pixel-wise OVERLAY of those sub-patches — an incoherent superposition, worse than fold's coherent downscaled view. (ToMe merges inside the network, after contextualisation, not at the input.) Kept in code, documented as not recommended.
3. **Proportional attention:** uncentred version collapsed CLS (fixed by centring); centred version is neutral for uniform (identical by construction) and slightly negative for quadtree in the frozen setting (−1.3 subset). Not adopted for now; could be re-tested under fine-tuning.
4. **Compute caveat (must be fixed before any efficiency claim):** the attention scorer's glimpse is a full DINOv2-B (reg4) at 224px ≈ 261 tokens — roughly the cost of the uniform-256 model itself. Approx. GMACs (scaling Quadformer's ViT-B 17.6 GMACs @196 linearly): main @100 ≈ 9 + glimpse ≈ 23 ⇒ ~32 GMACs vs uniform-256 ≈ 23. A cheap glimpse (ViT-S reg4 at ~112–160px, or the main model on a coarse 64-token pass) is required.

---

## 2026-10-16 — Cheap glimpse for the attention scorer
- New CLI: `--glimpse_model`, `--glimpse_size` (attention scorer); `--seed` (python/numpy/torch seeding; default unseeded as before).
- **Measured compute** (torch FlopCounterMode, forward, per image, GMACs) [M]: main DINOv2-B classifier 256 tokens + CLS **23.65**; 100 tokens + CLS **9.00**. Glimpse: ViT-B reg4 @224 (256 tok) 23.54 · ViT-S reg4 @224 6.23 · ViT-S @168 (144 tok) 3.40 · ViT-S @112 (64 tok) **1.52**.
  ⇒ attention-100 total: ViT-B glimpse 32.5 (more than uniform-256!) · ViT-S@168 12.4 (1.9× cheaper) · **ViT-S@112 10.5 (2.25× cheaper)**. Excludes Python tokenizer overhead (heap splitting), which is real wall-clock cost.
- **Placement at 100 tokens per glimpse** (300 images; head box 6.6%) [M]: ViT-B@224 bird 95.9% / head 63.2% · ViT-S@224 98.2% / 55.7% · ViT-S@168 98.1% / 53.1% · ViT-S@112 95.9% / 46.3%.
- Running: frozen probes attention-100 with ViT-S@112 and @168.

### Cheap-glimpse frozen probes, 100 tokens, DINOv2-B (3 seeds) [M]
| Config | Val | Test | Total GMACs |
|---|---|---|---|
| uniform 10×10 | 85.08 ± 0.14 | 84.73 ± 0.19 | 9.0 |
| attention, ViT-B reg4 @224 | 86.83 ± 0.30 | 87.78 ± 0.06 | 32.5 |
| **attention, ViT-S reg4 @168** | **86.06 ± 0.24** | **86.74 ± 0.10** | **12.4** |
| attention, ViT-S reg4 @112 | 84.25 ± 0.88 | 85.45 ± 0.12 | 10.5 |
| uniform 16×16 (ref) | 89.47 ± 0.10 | 89.26 ± 0.15 | 23.65 |
- Chosen on validation: **ViT-S @168** (+0.98 val, +2.01 test over uniform-100; ~1.9× cheaper than uniform-256). @112 is below uniform on validation ⇒ rejected.
- Fairness requirement for the fine-tuning test: also compare against a **compute-matched** uniform baseline. Main model ≈ 0.091 GMACs/token ⇒ 12.4 GMACs ≈ 136 tokens ⇒ uniform 12×12 = 144 tokens (≈ 13.2 GMACs).
- Fine-tuning (user-run): uniform-100 (token-matched) vs attention-100 ViT-S@168 vs uniform-144 (compute-matched), seeds 1 and 2, same recipe as C1/C2b.

### Incident: fine-tuning crash, Windows error 1455 (page file / commit limit) [M]
- User's `d_uniform100_s1` crashed after epoch 3 in a DataLoader worker: `Couldn't open shared file mapping ... error code 1455` (paging file too small).
- Contributing cause (agent error): a GPU benchmark was started while the user's run was active, adding processes. Lesson: never start GPU/heavy jobs without checking for a running user job.
- Underlying cause: train AND validation loaders used 4 persistent workers each (8 processes × ~0.7 GB; each Windows worker re-imports torch) + main 2.1 GB; RAM free 1.1 GB / commit 1.1 GB of 15.4 GB; the end-of-run test loader would spawn 4 more.
- Fix: validation and test loaders now use ≤2 non-persistent workers (`eval_kwargs`); training loader unchanged (4 persistent). Results unaffected (data loading only).

---

## 2026-10-16 — Decisive fine-tuning test: attention-guided 100 tokens vs uniform (user-run, 2 seeds) [M]
Recipe (all arms): DINOv2-B, `--eval_only --finetune --skip_probe --match_norm_eps --dropout 0.0 --drop_path 0.1 --finetune_epochs 15 --ft_warmup_epochs 2 --patience 0 --batch_size 20 --num_workers 4`, CLS readout, best epoch by validation (600 train images), test once (single view). Logs `d_*_s{1,2}.log` (UTF-16).
| Arm | Tokens | GMACs (measured, incl. glimpse) | Val s1 / s2 | Test s1 / s2 | **Test mean** | Macro-F1 mean | s/epoch |
|---|---|---|---|---|---|---|---|
| uniform 10×10 | 100 | 9.0 | 86.83 / 87.83 | 84.76 / 85.71 | **85.24** | 85.23 | ~40 |
| **attention-guided greedy (ViT-S reg4 glimpse @168)** | 100 | 12.4 | 89.50 / 89.67 | 88.54 / 88.49 | **88.52** | 88.45 | ~60 |
| uniform 12×12 (compute-matched) | 144 | ~13.2 | 90.83 / 89.17 | 87.80 / 88.06 | **87.93** | 87.87 | ~48 |
| uniform 16×16 (C1, earlier, unseeded) | 256 | 23.65 | 90.00 | 89.09 | 89.09 | 89.04 | ~74 |
Conclusions:
1. **Token-matched: +3.28 test (+2.25 val) over uniform-100**, seeds agree (88.54 / 88.49). Larger than the frozen-probe gain (+2.0). First clear fine-tuned win for adaptive tokens in the project.
2. **Compute-matched: +0.59 test over uniform-144** (attention above both uniform-144 seeds on test), but validation favours uniform-144 by 0.42 (val set is small: uniform-144 val varies 1.7 between seeds). Modest and not decisive; a per-run test SE is ≈0.43 pts.
3. **Near-256 accuracy at about half the compute:** 88.52 vs 89.09 (−0.57) at 12.4 vs 23.65 GMACs, with 2.56× fewer main-model tokens.
4. **Wall-clock caveat:** attention runs are the slowest per epoch (~60 s vs 48 s for uniform-144) because of the per-image Python tokenizer + glimpse. GMAC savings are not yet realised in time; a vectorised tokenizer is needed for any speed claim.
5. Uniform runs often peaked at the last epoch (ep 15); attention at ep 14 — all arms shared the recipe, but a longer schedule is a fair tie-breaker for the compute-matched comparison.

---

## 2026-10-16 — Vectorised tokenization (V9)
- `BatchTokens` (levels {z: patches from all images}, dest {z: flat slot b*N+j}, positions (B, N, 4)); `pack_tokenized()` fallback; `batch_tokenize()`; `ZAxisFusionBridge.forward_batch()` (one content call per level for the whole batch, scatter into (B, N, D), one position lookup for all tokens). Native `forward_batch` for `UniformTokenizer` and `GreedyQuadtreeTokenizer` (greedy heap moved into shared `_greedy_leaves()` used by both forward and forward_batch; patches/positions extracted for the whole batch with unfold + boolean masks). Fixed-quota `QuadtreeTokenizer` uses the pack fallback (bridge still batched). Wired into SSL forward, feature extraction and the classifier; `size_bias` accepts (B, N, K).
- Exactness [M] (20 real test images, fp32): token positions identical for every tokenizer (uniform 256/grid10/grid12/native, fixed quadtree, greedy pixel-blur/feature/attention at 100 and 256); embeddings match per-image path to ≤8.5e-5 (fold, TF32 GEMM shapes) and exactly 0 (merge).
- Regression on saved fine-tuned models (bf16 eval): C1 89.09 (exact), C2b 89.16 (vs 89.20), d_attn100_s1 88.45 (vs 88.54). Old per-image path reproduces 88.54 exactly on the same checkpoint; the batched bridge changes bf16 rounding (max token diff 8.8e-3 vs token RMS 0.117) ⇒ 11/5794 predictions flip. Rounding-level (< 1 per-run SE ≈ 0.43); logged results stand; future runs all use the batched path.
- Fine-tuning step time, DINOv2-B, B=20, 4 workers, old → new [M]: uniform-100 0.14 → 0.11 s · uniform-144 0.17 → 0.15 s · **attention-100 (ViT-S@168) 0.19 → 0.15 s** · fixed quadtree-256 0.38 → 0.34 s. Attention-100 now matches the compute-matched uniform-144 in wall-clock per step (was ~25% slower). Absolute times vary between sessions (GPU temperature / background load); compare within a session.

---

## 2026-10-17 — Repository restructured; pushed to github.com/Prithvi-Satish/Quadtree-model
Older entries quote pre-restructure paths. They map as follows:
- `*.log` (run logs) → `logs/`. Logs under `checkpoints/` are unchanged.
- All docs (`*.md`, dossier `.docx`) → `docs/`. Exceptions: `README.md` stays at the root, `preprint/README.md` → `docs/PREPRINT_GUIDE.md`, and `preprint/MASTER_PREPRINT_PROMPT.md` → `docs/`.
- `diag_*.py`, `robustness_suite.py`, `select_epoch_val.py`, `phase_b_summary.py` → `analysis/`. Run them from the repo root as `python analysis/<script>.py`; they resolve the root themselves.
- `download_*.py`, `monitor_gpu_health.py` → `scripts/`.
- Plant-era / pre-DINOv2 scripts (`eval_knn`, `finetune_fast`, `benchmark_label_efficiency`, `eval_benchmark_fast`, `verify_modifications`, `smoke_test_v3`, `test_full_pipeline`) → `legacy/`. They get a sys.path header and are not re-validated.
- Core modules and entry points stay at the root, so all training commands are unchanged: `quadtree_jepa.py`, `adaptive_tokenizer.py`, `train_and_evaluate_cub.py`, `train_and_evaluate_jepa.py`.
- Root `LICENSE` is now the project's MIT licence. The vendored lucidrains `vit_pytorch` keeps its own MIT licence at `vit_pytorch/LICENSE`.
- Removed the unused upstream `images/`.

---

## 2026-10-17 — Documentation consolidated (9 → 4 Markdown files)
- **New `docs/LEARNING_GUIDE.md`:** written for the current system (attention-guided greedy quadtree, fold bridge, DINOv2, CLS readout, eval discipline, lessons table, verified CPU walk-through). It keeps only the general-theory sections of the old knowledge bank: FlashAttention, SSL collapse/VICReg, glossary.
- **Removed as obsolete:**
  - `CONTEXT.md`: Sept plant-V3 agent quickstart, superseded by `RESEARCH_AGENT_PROMPT.md` and this log.
  - `mods.md`: V1–V5 change log, summarised above.
  - `knowledgebank.md` and the old `LEARNING_GUIDE.md`: they described the V2–V5 system and included claims later overturned (mean4 readout, VICReg λ, flip-only TTA, plant results).
  - `MASTER_PREPRINT_PROMPT.md`: described the old method and plant claims.
  - `PREPRINT_GUIDE.md`: its build steps moved into `README.md`.
- **Remaining Markdown:** `README.md`, `docs/RESEARCH_LOG.md`, `docs/LEARNING_GUIDE.md`, `docs/RESEARCH_AGENT_PROMPT.md`.
- **Still stale:** `preprint/main.tex` describes the plant-era system; it needs a rewrite around the CUB results.
