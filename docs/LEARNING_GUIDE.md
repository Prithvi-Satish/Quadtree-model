# QuadTree-JEPA: Learning Guide

This guide explains how the current system works and why it is built this way, from first principles to the code. It replaces the earlier `LEARNING_GUIDE.md`, `knowledgebank.md`, `mods.md` and `CONTEXT.md`. Those described the August–September plant/V2–V5 system, and several of their claims were later overturned. They remain in git history (commit `e46914c`).

- **Results and the full experimental record:** [RESEARCH_LOG.md](RESEARCH_LOG.md). This guide only states numbers that are recorded there.
- **Working rules for AI collaborators:** [RESEARCH_AGENT_PROMPT.md](RESEARCH_AGENT_PROMPT.md).

## Contents

1. [The idea in plain words](#1-the-idea-in-plain-words)
2. [The pipeline, step by step](#2-the-pipeline-step-by-step)
3. [The components and where they live](#3-the-components-and-where-they-live)
4. [Self-supervised pre-training (the JEPA path)](#4-self-supervised-pre-training-the-jepa-path)
5. [Training and evaluation discipline](#5-training-and-evaluation-discipline)
6. [Hands-on walk-through](#6-hands-on-walk-through)
7. [Hard-earned lessons](#7-hard-earned-lessons)
8. [Self-check questions](#8-self-check-questions)
- [Appendix: background theory](#appendix-background-theory)

---

## 1. The idea in plain words

**Tokens.** A Vision Transformer (ViT) cannot read an image directly. It cuts the image into square patches and turns each patch into one vector of 768 numbers, a *token*. The transformer then lets every token look at every other token (attention) and builds up an understanding of the whole image. The cost of attention grows with the *square* of the number of tokens, so fewer tokens means much less compute.

**The waste in a uniform grid.** A standard ViT uses the same grid for every image, for example 16×16 = 256 patches of equal size. In a bird photo most of those patches are sky, leaves or water. Telling a Tennessee Warbler from an Orange-crowned Warbler depends on a few small regions: the head, the eye-ring, the bill, the wing bars. A uniform grid spends the same budget on the background as on these regions.

**The quadtree.** A quadtree starts from big squares (64×64 px) and repeatedly splits the most important square into four smaller ones (32px, then 16px), until a fixed token budget is reached. Unimportant regions stay as one big, coarse token; important regions get many small, detailed tokens. Every image still produces exactly the same number of tokens (e.g. 100), so batches stay rectangular and fast.

**Who decides what is important.** That is the job of the *scorer*. The scorer that works best here is *attention-guided*: a small frozen ViT-S (DINOv2 with registers) looks at a cheap 168px "glimpse" of the image. The CLS token of its last layer attends to where the object is, and patches with high attention get split first.
- **Cost:** the glimpse adds 3.4 GMACs. The main model at 100 tokens costs 9.0 GMACs, against 23.65 at 256 tokens.
- **Measured placement:** at 100 tokens, 98% of the finest tokens land on the bird and 53% on the head, which covers 6.6% of the image.

**Reusing a pretrained model.** Learning features from 6,000 bird photos alone did not work: the early self-supervised runs collapsed to near-chance accuracy (Section 7). The project therefore reuses DINOv2 ViT-B, pretrained on 142M images. DINOv2 expects 14×14-pixel patches, but our tokens are 64, 32 or 16px. The *bridge* converts each patch into exactly the kind of token DINOv2 expects (Section 3.2), so the pretrained transformer blocks work from the first step.

**The result.**
- **Same token count:** fine-tuned on CUB-200, attention-guided 100 tokens reach 88.52% (2 seeds), against 85.24% for uniform 100 tokens.
- **Same compute:** uniform-144 reaches 87.93%. The gap is +0.59, which is modest.
- **vs. 256 tokens:** within 0.6 points of uniform 256 tokens (89.09%) at about half the compute.

## 2. The pipeline, step by step

The shapes below are for fine-tuning with a batch of B images and the attention-guided tokenizer at 100 tokens.

```text
image batch (B, 3, 504, 504), ImageNet-normalised                 train_and_evaluate_cub.py: CUB200Dataset
   │
   ├─▶ glimpse: resize to 168px → frozen ViT-S/14 reg4 → last-layer CLS→patch attention
   │            → attention map (B, 1, 504, 504), mean 1              adaptive_tokenizer.py: _cls_attention
   ▼
greedy quadtree (per image): pad to 512 → 8×8 = 64 roots of 64px
   repeat: split the splittable patch with the highest mean attention into 4
           (each split adds 3 tokens; 64 + 3k = 100 ⇒ 12 splits)    adaptive_tokenizer.py: _greedy_leaves
   ▼
BatchTokens: pixels of all patches grouped by size {64px, 32px, 16px},
             positions (B, 100, 4) = [x, y, level, side]           quadtree_jepa.py: BatchTokens
   ▼
bridge: one folded Linear per patch size → 768-d content
        + DINOv2 position embedding sampled at the patch centre
        → tokens (B, 100, 768)                                      quadtree_jepa.py: ZAxisFusionBridge.forward_batch
   ▼
prepend DINOv2's CLS token → (B, 101, 768)
   ▼
12 DINOv2-B transformer blocks (LayerScale, attention via SDPA)    vit_pytorch/vit.py: ViT
   ▼
CLS output (B, 768) → LayerNorm → MLP head → 200 class logits      quadtree_jepa.py: QuadtreeClassifier
```

## 3. The components and where they live

| File | Class / function | Role |
|---|---|---|
| `adaptive_tokenizer.py` | `GreedyQuadtreeTokenizer` | Greedy score-driven quadtree (the method). Scorers: `variance`, `pixelblur`, `feature` (ShuffleNet), `attention` (glimpse ViT) |
| `quadtree_jepa.py` | `UniformTokenizer` | Baseline: uniform n×n grid (`grid=10` → 100 tokens) |
| `quadtree_jepa.py` | `QuadtreeTokenizer` | Earlier fixed-quota quadtree (always 20/160/60/16 tokens at 64/32/16/8px, chosen by luminance variance); kept for comparison |
| `quadtree_jepa.py` | `BatchTokens`, `batch_tokenize` | Batched token container; the vectorised path used everywhere |
| `quadtree_jepa.py` | `ZAxisFusionBridge` | Patch pixels → 768-d tokens with positions |
| `quadtree_jepa.py` | `QuadtreeJEPA` | Holds tokenizer, bridge and encoder; SSL forward; feature extraction (`readout='cls'`) |
| `quadtree_jepa.py` | `QuadtreeClassifier` | Fine-tuning model: CLS readout + MLP head |
| `vit_pytorch/vit.py` | `ViT`, `load_pretrained_vit_weights` | Token-to-token transformer; strict timm weight loader (raises on any unmapped tensor) |
| `train_and_evaluate_cub.py` | `build_model`, `run_finetuning`, `evaluate_frozen_probe` | CUB pipeline: SSL, frozen probe, fine-tuning |

### 3.1 The greedy quadtree tokenizer

- **Start:** the 504px image is padded to 512px and cut into 64 root patches of 64px.
- **Score maps:** for every patch size, the scorer gives each candidate patch a score.
  - `attention`: mean glimpse attention inside the patch.
  - `pixelblur`: how much detail is lost if the patch is embedded at low resolution.
- **Greedy loop:** a max-heap holds all splittable patches. The best one is popped and replaced by its four children, until `budget` tokens exist. Ties are broken by luminance variance.
- **Patch sizes:** 64 → 32 → 16px (`min_patch=16`). Splitting below 16px adds tokens but no information: the bridge embeds every patch at the 14px native patch size anyway.
- **Budget:** one root token plus 3 per split, so valid budgets are 64 + 3k (64, 100, 121, …, 256).
- **Busy vs. simple images:** a busy image spends its splits where the detail is, and a simple one spends them on the object.

### 3.2 The bridge ("fold" mode)

DINOv2 turns a 14×14 patch into a token with a learned convolution (the *patch embedding*). Our patches are 64, 32 or 16px. For each patch size, the bridge's Linear layer is set to exactly this chain:

1. Undo our dataset normalisation, then apply DINOv2's normalisation.
2. Resize the s×s patch to 14×14 (bilinear, antialiased when shrinking).
3. Apply DINOv2's trained 14×14 patch convolution.

All three steps are linear, so their product is **one** matrix. `init_from_timm` builds it by pushing one-hot images through the resize. Nothing new needs to be learned: a 64px background patch becomes the token DINOv2 would produce for a blurred 14px version of it.

**Position:** DINOv2's learned position grid is sampled (bilinearly) at the patch's true centre.

**Measured effect:** on a frozen ImageNet ViT-B, the probe scores 5.26% with a randomly initialised bridge and 56.77% with the folded one, before any training.

### 3.3 Readout: the CLS token

`QuadtreeClassifier` prepends DINOv2's pretrained CLS token and classifies its final output. This replaces two earlier readouts:
- **Mean of the last 4 layers' patch tokens (`mean4`):** a weak readout. It made SSL look far more useful than it was (Section 7).
- **The attentive pooler:** it learned too slowly from its near-zero initial query.

### 3.4 Batched (vectorised) tokenization

- **Per-image work:** the greedy decision is per image, because each image has its own tree.
- **Batched work:** everything else runs once for the whole batch.
  - Patches are cut with `unfold` and grouped by size.
  - The bridge runs one GEMM per size and scatters the results into each image's token slots.
  - All positions are looked up in one call.
- **Speed:** an attention-guided fine-tuning step went from 0.19 to 0.15 s, the same as uniform-144.

## 4. Self-supervised pre-training (the JEPA path)

The repository also contains the self-supervised objective the project started with: I-JEPA-style latent prediction (`QuadtreeJEPA.forward_batch`, `run_pretraining`).

- **Teacher and student.**
  - The *teacher* is an EMA copy of the bridge **and** the encoder. It sees all tokens.
  - The *student* sees only the context tokens, for example the coarse 70% of the tree.
  - A cross-attention *predictor* must predict the teacher's features at the hidden (target) positions.
- **Predictor queries:** a learned mask token plus the target *positions only*, never the target pixels. If pixels were included, the predictor could copy the answer.
- **Masking:** two modes are mixed. Cross-scale (coarse → fine, or fine → coarse) and a random split.
- **Loss:** `25 × cosine-distance invariance` + `25 × variance hinge` + covariance penalty. The variance and covariance terms are computed **over images** (via an expander head), not over tokens.

**Status:** with DINOv2 and the CLS readout, SSL on 6k CUB images gave at most small gains (+1.96 for the fixed quadtree, −1.50 for uniform, frozen probe). The current results therefore fine-tune DINOv2 directly (`--eval_only --finetune`).

## 5. Training and evaluation discipline

- **Model selection on validation only.** 600 training images (3 per class, stratified, fixed seed) are held out for validation. The best epoch is chosen there, and the test set is evaluated **once**. An early pipeline picked the best epoch on test, which inflates results.
- **Seeds.** Report at least 2 seeds. A single run's test standard error is about 0.4 points, so differences below ~1 point need several seeds.
- **Compare at matched compute, not only matched tokens.** The adaptive tokenizer pays for the glimpse model. Uniform-144 is the compute-matched baseline for attention-100.
- **Fine-tuning recipe.**
  - DINOv2-B; dropout 0 (dropout 0.1 broke the pretrained features); drop-path 0.1.
  - Layer-wise LR decay 0.75; mixup 0.2; label smoothing 0.05; 15 epochs with 2 warmup.
  - Bridge and CLS learning rates scaled to each tensor's RMS: a fixed LR rewrote the tiny folded bridge weights by tens of percent per step.
- **Behavioural checks** (`analysis/robustness_suite.py`) test whether the model looks at the bird rather than the background. Measured on the 256-token fine-tuned models, uniform and quadtree:
  - **Bird alone:** −1.1 to −1.3 points.
  - **Bird on another species' background:** −4.5 to −5.2 points, and predictions never shift toward the background's species.
  - **Masking parts:** masking the crown or eyes costs more than masking random bird regions.

## 6. Hands-on walk-through

Run from the repository root. This runs on CPU with no downloads.

```python
import torch
from quadtree_jepa import UniformTokenizer, ZAxisFusionBridge, batch_tokenize
from adaptive_tokenizer import GreedyQuadtreeTokenizer

torch.manual_seed(0)
imgs = torch.randn(2, 3, 504, 504)                    # 2 images, already dataset-normalised
imgs[:, :, 150:350, 150:350] *= 3                     # a "busy" region in the middle

for name, tok in [("uniform 10x10", UniformTokenizer(grid=10)),
                  ("greedy pixel-blur, 100", GreedyQuadtreeTokenizer(budget=100, scorer="pixelblur"))]:
    bt = batch_tokenize(tok, imgs)                    # BatchTokens: patches per level + positions (B, N, 4)
    side, count = torch.unique(bt.positions[0, :, 3].round(), return_counts=True)
    print(f"{name:24s} tokens/image: {bt.N} | patch side px -> count: "
          f"{dict(zip(side.int().tolist(), count.tolist()))}")

bridge = ZAxisFusionBridge()                          # random; init_from_timm() folds in the pretrained patch conv
tokens = bridge.forward_batch(bt)
print("bridge output:", tuple(tokens.shape))          # (2, 100, 768): one 768-d vector per token
```

Output:

```text
uniform 10x10            tokens/image: 100 | patch side px -> count: {50: 100}
greedy pixel-blur, 100   tokens/image: 100 | patch side px -> count: {16: 32, 32: 8, 64: 60}
bridge output: (2, 100, 768)
```

- **Uniform tokenizer:** every patch is ~50px of the original image.
- **Greedy tokenizer:** 32 fine 16px tokens go to the busy centre, and 60 coarse 64px tokens cover the plain background.

Next steps:
- Swap in `scorer="attention", glimpse_model="vit_small_patch14_reg4_dinov2.lvd142m", glimpse_size=168`. This downloads the glimpse model and runs faster on GPU.
- Visualise the placement with `python analysis/diag_bird_focus.py`.

## 7. Hard-earned lessons

Each lesson is backed by a measurement in the research log or in the earlier change log.

| Lesson | What happened | Fix / rule |
|---|---|---|
| 6k images are too few to learn features with SSL | Sept–Oct SSL runs on CUB: frozen probe 0.90–5.8%, features nearly identical across images (inter-image cosine 0.73–0.999) | Start from a pretrained backbone (ImageNet ViT-B, then DINOv2-B) and a pretrained input path |
| A random patch embedding wastes pretrained blocks | Frozen probe 5.26% (random bridge) vs 56.77% (folded bridge) | Fold the pretrained patch conv into the bridge (Section 3.2) |
| Positions can drown content | V6: position + scale embeddings ~1.7× larger than content; images 92–95% identical before training | Balance input scales; with the fold, content and position come from the pretrained model |
| Anti-collapse statistics over tokens can be gamed | Token-level variance was satisfied by positional variety while all images were identical (`img_cos` 0.999) | Compute variance/covariance over images |
| The predictor can cheat | Predictor queries containing target pixels let it copy the teacher | Queries = mask token + target positions only |
| A shared module escapes the EMA | One bridge fed both student and teacher, so it could move both together | The teacher has its own EMA bridge |
| A weak readout can fake an SSL gain | "+23 points from SSL" with the `mean4` readout; with CLS, +1.96 / −1.50 | Always check the conclusion under the strongest readout |
| Selecting on test inflates results | Early fine-tuning saved the best epoch by test accuracy | Stratified validation split; test once |
| A fixed LR can destroy small pretrained weights | Folded bridge weights (RMS ~1e-4–1e-2) were rewritten by Adam at LR 5e-5; validation 1% | Per-tensor LR scaled to weight RMS |
| Dropout can break pretrained features | Dropout 0.1 on DINOv2: 5% train accuracy for a linear probe on CLS; 0 → 100% | Dropout 0, drop-path 0.1 |
| Silent partial weight loading | A DINOv2 load would have dropped all LayerScale tensors without an error (old `strict=False` loader) | Loader raises on any unmapped tensor |
| Some augmentations break variance-based scorers | Equalize/AutoContrast/Solarize flatten the luminance histogram, so splits become random | Variance-preserving augmentations only (rotate, translate, mild colour jitter) |
| Cached features must be deterministic | Probe features once came from augmented images (±2–3 points between runs) | Eval transforms for all feature caches |
| Frozen blocks prefer uniform tokens | Frozen probe at 256 tokens: uniform 89.26 vs fixed quadtree 88.13 (DINOv2) | Judge adaptive tokens after fine-tuning, when the blocks adapt |
| Tricks from token-merging papers did not transfer | Merge embedding ≡ embedding the pixel overlay (linearity); merge + uncentred proportional attention collapsed the CLS probe (27.6% at 256 tokens) | Fold mode, no proportional attention |
| Batched ≠ bit-identical in bf16 | Vectorised bridge: same tokens and fp32 embeddings, but bf16 rounding flipped 11/5794 predictions | Compare within one code path; differences under ~0.1 point are rounding |

## 8. Self-check questions

- Why does a 100-token adaptive model need a cheaper glimpse model than the main model to be worth it?
- Why does the bridge fold give in-distribution tokens without any training, and why can't it work for a non-linear resize?
- Why is `min_patch=16` and not 8 with a 14px-patch backbone?
- What would go wrong if the JEPA predictor's queries included target pixels?
- Why is uniform-144, not uniform-100, the fair baseline for attention-guided 100 tokens?
- Why can a frozen probe favour uniform tokens while fine-tuning favours adaptive ones?

---

## Appendix: background theory

These sections come from the earlier knowledge bank (September 2026). They are kept because the theory is general. Where they mention project specifics (fixed K=256, VICReg weights, the V3–V5 code), those describe the older system. Section 2 of this guide describes the current one.

### A.1 FlashAttention-2 & FlashAttention-3

#### Context & Origin
> **Prompt / Discussion Context**:
> When analyzing whether static vs. dynamic quadtree variance is industry standard, the user asked:
> *"Is this industry standard or is there a way to do this dynamically? Be critical and objective."*
> 
> In response, the reality of modern foundation vision models (I-JEPA, DINOv2, CLIP) was explained:
> > *"In large-scale production foundation models, nobody uses handcrafted quadtrees. The industry standard is uniform dense grids (e.g. fixed 14x14 or 16x16 patches) processed with FlashAttention-2 / FlashAttention-3. Modern GPUs achieve maximum TFLOPs on dense matrix multiplications, and dense ViTs with FlashAttention often run 3x-8x faster in wall-clock time than recursive quadtrees."*
> 
> This prompted the user to ask for a dedicated technical explanation of **FlashAttention-2 and 3**.

---

#### The Memory Hierarchy & The Memory Wall
Standard multi-head self-attention computes:

$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V$$

For a sequence of length $N$ with embedding dimension $d$:
1. Compute $S = QK^T \in \mathbb{R}^{N \times N}$ $\rightarrow$ Write $N \times N$ matrix to GPU VRAM (High Bandwidth Memory, HBM).
2. Compute $P = \text{Softmax}(S) \in \mathbb{R}^{N \times N}$ $\rightarrow$ Read $S$ from HBM, compute Softmax, write $P$ back to HBM.
3. Compute $O = PV \in \mathbb{R}^{N \times d}$ $\rightarrow$ Read $P$ and $V$ from HBM, write $O$ to HBM.

```
GPU Memory Hierarchy:
[ SRAM (Fastest on-chip cache: ~20 TB/s bandwidth, ~100-200 KB per Streaming Multiprocessor) ]
                     ↕ (FlashAttention tiles Q, K, V entirely within SRAM)
[ HBM / VRAM (Slow main memory: ~1-3 TB/s bandwidth, 24-80 GB capacity) ]
```

* **The Bottleneck**: GPU compute units (Tensor Cores) perform math at hundreds of TFLOPs, but waiting to read and write the $N \times N$ intermediate attention matrix across the slower memory bus causes severe compute stalling (**Memory-Bandwidth Bound**).

---

#### Tiling & Online Softmax Mechanics
FlashAttention never materializes the $N \times N$ matrix in HBM. Instead, it:
1. Loads small blocks of $Q, K, V$ into SRAM ($B_r \times d$ and $B_c \times d$).
2. Uses the **Online Softmax Trick** to compute Softmax iteratively across tiles:

$$m_{\text{new}} = \max(m_{\text{prev}}, \max(S_i)), \quad d_{\text{new}} = d_{\text{prev}} e^{m_{\text{prev}} - m_{\text{new}}} + \sum e^{S_i - m_{\text{new}}}$$

$$O_{\text{new}} = \frac{d_{\text{prev}} e^{m_{\text{prev}} - m_{\text{new}}} O_{\text{prev}} + P_i V_i}{d_{\text{new}}}$$

---

#### FlashAttention-2 vs. FlashAttention-3 Architectural Differences

| Feature | FlashAttention-1 (2022) | FlashAttention-2 (2023) | FlashAttention-3 (2024) |
| :--- | :--- | :--- | :--- |
| **Peak Theoretical GPU TFLOPs** | $\sim 30\% - 40\%$ | $\sim 50\% - 73\%$ (Ampere/Ada/Hopper) | **$\sim 75\% - 85\%$ (Hopper H100/H200)** |
| **Parallelization Scheme** | Parallel over Batch & Heads | **Parallel over Sequence Length ($N$)** across Thread Blocks | Warp-Group asynchronous execution |
| **Non-Matmul Overhead** | Frequent rescaling | Reduced non-GEMM FLOPs in backward pass | Overlapped Softmax scaling & GEMM |
| **Hardware Primitives** | Standard CUDA Threads | Warp-level Matrix Multiply (WMMA) | **WGMMA** (Warp-Group MMA) + **TMA** (Tensor Memory Accelerator) |
| **Precision** | FP16, BF16 | FP16, BF16 | **FP8 (Tensor Cores)** + FP16/BF16 |

* **FlashAttention-2**: Solved thread-block idling for small batch sizes by parallelizing over the sequence dimension $N$, minimizing sync barriers.
* **FlashAttention-3**: Tailored for NVIDIA Hopper architecture. Uses hardware Tensor Memory Accelerators (TMA) to prefetch subsequent tiles into SRAM asynchronously while Tensor Cores simultaneously multiply previous tiles (ping-pong pipelining).

### A.2 Dimensional Representation Collapse in Non-Contrastive SSL, Trivial Global Minima, and VICReg Ratio Dynamics ($\mu / \lambda$)

#### Context & Origin
> **Prompt / Discussion Context**:
> Following a 30-epoch self-supervised pre-training run on CUB-200-2011 where the MSE loss successfully decreased to `0.014` but the downstream frozen linear probe scored `0.81% Top-1 Accuracy` (random chance on 200 classes is $0.50\%$), the user asked:
> *"So none of these hinder our core implementations right? Ok implement, add to mods.md and knowledge bank."*

---

#### The Mathematics of Non-Contrastive SSL Collapse

In contrastive learning frameworks (e.g., SimCLR, MoCo, InfoNCE), representation collapse is prevented by an explicit **negative pair repulsive loss**:
$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(q, k_+) / \tau)}{\exp(\text{sim}(q, k_+) / \tau) + \sum_{i} \exp(\text{sim}(q, k_{-, i}) / \tau)}$$

In non-contrastive and predictive architectures (I-JEPA, BYOL, SimSiam, VICReg), there are **no negative pairs**. The network minimizes the predictive distance:
$$\mathcal{L}_{\text{inv}} = \|\hat{\mathbf{y}} - \mathbf{y}\|^2$$

#### The Trivial Global Minimum
Because there is no repulsive term, the loss function possesses a trivial global minimum:
$$\forall \mathbf{x}, \quad f_{\theta}(\mathbf{x}) = \mathbf{c} \quad (\text{where } \mathbf{c} \in \mathbb{R}^d \text{ is an arbitrary constant vector})$$
Under this condition:
$$\hat{\mathbf{y}} = \mathbf{c}, \quad \mathbf{y} = \mathbf{c} \implies \mathcal{L}_{\text{inv}} = \|\mathbf{c} - \mathbf{c}\|^2 = \mathbf{0.0}$$
The optimization algorithm achieves a perfect score of zero without learning any semantic visual features.

---

#### VICReg Anti-Collapse Regularizer & Ratio Stability ($\mu / \lambda$)

To prevent dimensional collapse, VICReg (*Bardes et al., ICLR 2022*) introduces two statistical regularizers on the batch representations $Z \in \mathbb{R}^{B \times d}$:

$$\mathcal{L}_{\text{total}} = \lambda \cdot s(Z, Z') + \mu \cdot v(Z) + \nu \cdot c(Z)$$

1. **Invariance Loss $s(Z, Z')$**:
   $$s(Z, Z') = \frac{1}{B} \sum_{i=1}^B \|z_i - z'_i\|_2^2$$
2. **Hinge Variance Regularizer $v(Z)$**:
   $$v(Z) = \frac{1}{d} \sum_{j=1}^d \max\left(0, 1 - \sqrt{\text{Var}(z_{\cdot, j}) + \epsilon}\right)$$
   Forces the standard deviation across sample embeddings to be $\ge 1.0$ along every embedding dimension $j \in \{1, \dots, d\}$.
3. **Covariance Decorrelation Regularizer $c(Z)$**:
   $$c(Z) = \frac{1}{d} \sum_{i \ne j} [C(Z)]_{i, j}^2 \quad \text{where } C(Z) = \frac{1}{B - 1} \sum_{k=1}^B (z_k - \bar{z})(z_k - \bar{z})^T$$
   Forces off-diagonal covariance terms toward zero, preventing informational redundancy (all dimensions copying each other).

---

#### Why the Loss Ratio Matters ($\mu / \lambda = 1.0$)

The authors of VICReg empirically proved that maintaining $\lambda = \mu = \mathbf{25.0}$ ($\mu / \lambda = \mathbf{1.0}$) and $\nu = \mathbf{1.0}$ is required for mathematical stability:
* If $\mu \ll \lambda$ (e.g. $\mu / \lambda = 0.05$ as in our earlier run), the gradient of the invariance loss $\nabla_{\theta} \mathcal{L}_{\text{inv}}$ overpowers the variance gradient by $20\times - 500\times$, allowing the network to collapse to $\sigma \rightarrow 0.03$.
* If $\mu / \lambda = 1.0$ ($\lambda = 25, \mu = 25$), any tendency toward dimensional collapse incurs a massive $25.0 \times 1.0 = \mathbf{25.0}$ penalty, strictly forbidding constant vector collapse and maintaining maximum feature rank.

### A.3 Foundational Deep Learning & Vision Transformer Glossary (The 11 Core Primitives)

#### Context & Origin
> **Prompt / Discussion Context**:
> To establish deep first-principles mastery across all theoretical, mathematical, and algorithmic layers of the QuadTree-JEPA system, the user requested an exhaustive, rigorous breakdown of 11 fundamental concepts:
> 
> 1. `self attention compute/computing`
> 2. `vit backbone(what tf is actually a backbone what does it even mean to say vit backbone)`
> 3. `transformer&12-layer transformer( what happens in each layer, is more layers good or bad, what is the point in multiple layers, what happens if you have multiple layers)`
> 4. `the 3 in Image(3,512,512)`
> 5. `top k selection`
> 6. `patches by level dictionary and what each number is`
> 7. `tensor,tensor shape`
> 8. `embedding dimension`
> 9. `grouped linear projections`
> 10. `2D continuous spatial embedding`
> 11. `1D discrete scale embedding`

---

#### A.3.1 Tensors, Dimensions, and Tensor Shapes

A **tensor** is the universal mathematical data structure of deep learning. It is an $N$-dimensional numerical array that generalizes scalars, vectors, and matrices:
- **0D Tensor (Rank 0)**: Scalar (a single number, e.g. `loss = 0.014`).
- **1D Tensor (Rank 1)**: Vector (a 1D list of numbers, e.g. `scale_embedding = [0.12, -0.45, ..., 0.88]`, shape: `(768,)`).
- **2D Tensor (Rank 2)**: Matrix (a table of rows and columns, e.g. `weight_matrix`, shape: `(768, 768)`).
- **3D Tensor (Rank 3)**: A volume or sequence of vectors (e.g. `token_sequence`, shape: `(B, N, D) = (20, 256, 768)`).
- **4D Tensor (Rank 4)**: A batch of image volumes (e.g. `image_batch`, shape: `(B, C, H, W) = (20, 3, 504, 504)`).

#### Memory Layout & Strides
In physical GPU VRAM, memory is strictly a flat 1-dimensional line of bytes. A tensor shape `(20, 256, 768)` is an abstraction maintained by **strides**: the number of memory addresses the GPU must skip to move one step along each dimension:
$$\text{Memory Address}(b, n, d) = \text{Base} + b \times (256 \times 768) + n \times (768) + d \times (1)$$
When tensors are **contiguous**, CUDA threads read consecutive 32-bit floats in parallel memory bursts (coalesced memory access), maximizing hardware memory bandwidth.

---

#### A.3.2 The "3" in Image(3, 512, 512) — RGB Color Channels

In computer vision, raw digital images are represented as tensors of shape `(C, H, W)`:
- $C = 3$: Number of color channels (**Red, Green, Blue**).
- $H = 512$: Height in spatial pixels.
- $W = 512$: Width in spatial pixels.

#### Why Exactly 3?
The number 3 reflects **human biological trichromacy** and the physics of digital imaging sensors:
1. **Biological Origin**: The human retina has three types of cone photoreceptor cells sensitive to short (blue, ~420 nm), medium (green, ~534 nm), and long (red, ~564 nm) wavelengths of electromagnetic radiation.
2. **Camera Bayer Filters**: Camera sensors use a Bayer color filter array placed over a grid of photodiodes to measure photon counts across these three spectral bands.
3. **Data Representation**: An image `(3, 512, 512)` is physically **three distinct $512 \times 512$ numerical matrices stacked on top of each other**:
   - Channel 0: Red photon intensity per pixel ($0.0$ to $1.0$ normalized).
   - Channel 1: Green photon intensity per pixel.
   - Channel 2: Blue photon intensity per pixel.
   - Total pixel values: $3 \times 512 \times 512 = 786,432$ floating-point numbers per image.

---

#### A.3.3 What is a "Backbone" and Why Do We Call It That?

In machine learning architecture, the **Backbone** refers to the central, task-agnostic neural engine responsible for extracting general visual representations from raw input data.

```
                    ┌─────────────────────────┐
                    │ Raw Input: (3, 504, 504)│
                    └────────────┬────────────┘
                                 │
                                 ▼
   ╔═════════════════════════════════════════════════════╗
   ║               THE "BACKBONE" (ViT-Base)             ║
   ║                                                     ║
   ║   12-Layer Transformer Blocks (D=768, Heads=12)     ║
   ║   Extracts general-purpose visual features:         ║
   ║   - Edges, textures, contours, 3D parts, semantics   ║
   ╚═════════════════════════════════════════════════════╝
                                 │
                 Output Features: (B, 256, 768)
                                 │
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
  [ HEAD A ]               [ HEAD B ]               [ HEAD C ]
Classification Head     JEPA Predictor Head     Detection / Bounding Box
(Linear probe: 200 cls) (Predicts masked tokens)(Locates objects in scene)
```

#### Why the Anatomy Metaphor?
Just as a biological vertebrate's **backbone (spinal column)** supports the entire skeletal structure and connects to various interchangeable limbs (arms, legs, wings), a deep learning **backbone** provides the structural representation upon which interchangeable **heads** are mounted:
- You keep the exact same backbone and swap the head:
  - Attach a `Linear(768, 200)` head $\to$ Bird classifier.
  - Attach a `Linear(768, 18)` head $\to$ Plant leaf disease classifier.
  - Attach a 3-layer cross-attention transformer $\to$ Self-supervised JEPA predictor.
- This decoupling allows the backbone to be pre-trained once and reused across dozens of distinct downstream tasks.

---

#### A.3.4 Self-Attention Compute & Mechanics ($\mathcal{O}(N^2)$ Complexity)

Self-attention allows every token in an image to dynamically interact with and gather information from every other token, regardless of spatial distance.

```
Given Token Sequence: X in R^(N x D)  (e.g. N=256, D=768)

Step 1: Linear Projections into Q, K, V
        Q = X * W_Q    (Query: "What am I looking for?")
        K = X * W_K    (Key:   "What information do I contain?")
        V = X * W_V    (Value: "What raw features do I pass along?")

Step 2: Pairwise Dot-Product Attention Matrix (O(N^2))
        S = (Q * K^T) / sqrt(d_k)   ---> Shape: (N, N) = (256, 256) = 65,536 interactions!

Step 3: Row-Wise Softmax Normalization
        A = Softmax(S, dim=-1)      ---> Every row sums to 1.0 (Attention weights)

Step 4: Weighted Aggregation of Values
        Output = A * V              ---> Shape: (N, D)
```

#### Why Attention is $\mathcal{O}(N^2)$ (The Quadratic Bottleneck)
In convolution, computing an output pixel takes $\mathcal{O}(K^2)$ operations where $K=3$ (independent of image size).
In self-attention:
- Every token $i \in \{1, \dots, N\}$ must compute a dot product with every token $j \in \{1, \dots, N\}$.
- For $N = 256$ tokens: $256 \times 256 = \mathbf{65,536}$ attention scores.
- For $N = 1,024$ tokens: $1,024 \times 1,024 = \mathbf{1,048,576}$ attention scores ($16\times$ more compute for $4\times$ the tokens!).
- For $N = 4,096$ tokens: $4,096 \times 4,096 = \mathbf{16,777,216}$ attention scores ($256\times$ more compute!).
This is why QuadTree-JEPA uses a **fixed budget of $K=256$ tokens**: it bounds the quadratic attention matrix to a constant $65,536$ operations per head per layer, preventing GPU memory exhaustion.

---

#### A.3.5 Transformers & 12-Layer Transformer Hierarchies

A 12-layer Vision Transformer (ViT-Base) stacks 12 identical computational blocks in series. Each block consists of:
1. **Pre-Layer Normalization 1**: Normalizes feature activations to zero mean and unit variance.
2. **Multi-Head Self-Attention (MHSA)**: Global inter-token communication across 12 attention heads ($d_h = 768 / 12 = 64$).
3. **Residual Skip Connection 1**: $\mathbf{x}' = \mathbf{x} + \text{MHSA}(\text{LN}_1(\mathbf{x}))$.
4. **Pre-Layer Normalization 2**: Stabilizes activations before the MLP.
5. **Multi-Layer Perceptron (MLP / FFN)**: Two linear layers expanding $768 \to 3072 \to 768$ with GELU activation, performing non-linear feature synthesis on each token independently.
6. **Residual Skip Connection 2**: $\mathbf{x}_{\text{out}} = \mathbf{x}' + \text{MLP}(\text{LN}_2(\mathbf{x}'))$.

```
[ Input Tokens: (B, 256, 768) ]
       │
       ▼
 ┌─────────────┐
 │   Layer 1   │ ──> Low-Level Features: High-frequency edges, color contrasts, local gradients
 └──────┬──────┘
        │
 ┌─────────────┐
 │ Layers 2-4  │ ──> Texture Primitives: Repetitive patterns, feather barbules, leaf venation
 └──────┬──────┘
        │
 ┌─────────────┐
 │ Layers 5-8  │ ──> Object Sub-Assemblies: Beaks, claws, eye-rings, fungal lesions, margins
 └──────┬──────┘
        │
 ┌─────────────┐
 │ Layers 9-11 │ ──> High-Level Gestalt: Whole-body anatomy, bird posture, multi-scale relations
 └──────┬──────┘
        │
 ┌─────────────┐
 │  Layer 12   │ ──> Task-Specific Semantics: Species-distinguishing fine-grained features
 └──────┬──────┘
        │
        ▼
[ Output Features: (B, 256, 768) ]
```

#### Is Having More Layers Good or Bad?
- **Benefits of Depth**:
  - **Hierarchical Abstraction**: Just as human visual cortex processes V1 (edges) $\to$ V2 (textures) $\to$ V4 (shapes) $\to$ IT (object identity), depth enables exponential expressive power that shallow networks cannot replicate with the same parameter count.
  - **Compositionality**: A 12-layer model can compose 12 sequential rounds of relational reasoning between distant tokens.
- **Drawbacks & Trade-offs**:
  - **Data Hunger**: Each layer adds parameters (~7M per layer in ViT-B). More layers require exponentially more training data to prevent overfitting.
  - **Memory & Latency**: Forward and backward passes require storing intermediate activation tensors for all 12 layers, increasing VRAM consumption.
  - **Vanishing/Exploding Gradients**: Mitigated in modern ViTs through Pre-LayerNorm and residual connections, but training 24+ layers still requires careful learning rate warmup and stochastic depth (DropPath).

---

#### A.3.6 Embedding Dimension ($D = 768$)

The **embedding dimension** $D = 768$ is the length of the continuous numerical vector that represents every individual token.
- Regardless of whether a patch originated from a coarse $64 \times 64$ region or a microscopic $8 \times 8$ region, it is projected into a vector of exactly **768 floating-point numbers**:
  $$\mathbf{t}_i = [e_1, e_2, e_3, \dots, e_{768}] \in \mathbb{R}^{768}$$

#### Geometric Meaning in Latent Space
This vector represents a coordinate in a **768-dimensional geometric space**:
- If two tokens describe similar visual concepts (e.g., two patches showing black wing feathers from different birds), their vectors point in nearly identical directions:
  $$\text{Cosine Similarity}(\mathbf{t}_A, \mathbf{t}_B) = \frac{\mathbf{t}_A \cdot \mathbf{t}_B}{\|\mathbf{t}_A\| \|\mathbf{t}_B\|} \approx 0.92$$
- If two tokens describe unrelated concepts (e.g., a blue sky patch vs. a sharp beak tip), their vectors are nearly orthogonal:
  $$\text{Cosine Similarity}(\mathbf{t}_{\text{sky}}, \mathbf{t}_{\text{beak}}) \approx 0.05$$
- $D = 768$ is the standard "Base" dimension established by BERT and ViT-Base, providing sufficient capacity to simultaneously encode color, texture, spatial position, and scale semantics without excessive computational cost.

---

#### A.3.7 Vectorized Top-$k$ Selection on CUDA

In QuadTree tokenization, we must identify which patches contain the highest visual complexity (variance) to subdivide them into finer quadrants.

```
Given 64 Level 0 Patches:
Variance Array: [0.02, 0.45, 0.11, 0.89, 0.03, 0.72, ..., 0.15] (64 values)

Sequential CPU Way (Slow):
Python loop -> sort() on CPU -> 64 host-to-device PCIe sync stalls (130 ms)

Vectorized CUDA Top-K (Ultra-Fast):
torch.topk(variances, k=20, dim=-1) in 1 parallel GPU kernel (0.05 ms)
Output:
  topk_values:  [0.89, 0.72, 0.45, ...] (20 highest variance values)
  topk_indices: [3,    5,    1,    ...] (exact spatial coordinates to subdivide)
```

By executing `torch.topk` directly on GPU tensors:
- The GPU uses a **parallel bitonic selection network** across thousands of CUDA cores.
- The selection completes in $0.05\text{ ms}$ without a single CPU-GPU synchronization barrier (`.item()` calls eliminated).

---

#### A.3.8 The `patches_by_level` Dictionary & Token Budget Numbers

In `VectorizedQuadTreeTokenizer`, the output is packaged as a dictionary of tensors grouping patches by hierarchical level:

```python
patches_by_level = {
    '0': Tensor(B,  20, 3, 64, 64),  # Level 0 (Coarse Macro Scale)
    '1': Tensor(B, 160, 3, 32, 32),  # Level 1 (Intermediate Scale)
    '2': Tensor(B,  60, 3, 16, 16),  # Level 2 (Fine Feature Scale)
    '3': Tensor(B,  16, 3,  8,  8),  # Level 3 (Microscopic Detail Scale)
}
```

#### The Exact Token Budget Math ($20 + 160 + 60 + 16 = 256$)

| Level | Patch Spatial Size | Total Patches in Budget | Role in Representation | Visual Analogy |
| :---: | :---: | :---: | :--- | :--- |
| **0** | $64 \times 64$ pixels | **20 tokens** | Global scene layout, background sky, foliage, broad context | Panoramic view |
| **1** | $32 \times 32$ pixels | **160 tokens** | Major anatomical structures, bird body, wings, branches | Standard photo |
| **2** | $16 \times 16$ pixels | **60 tokens** | High-detail zones: head, wing bars, tail feathers, leaf lesions | Zoom lens |
| **3** | $8 \times 8$ pixels | **16 tokens** | Micro-diagnostic focal points: beak tip, eye-ring, fungal spores | Macro / Microscope |
| **TOTAL** | — | **256 tokens** | **Guaranteed fixed sequence length for batched GPU GEMMs** | **Complete Multi-Scale Budget** |

#### Why Group by Level in a Dictionary?
Patches at Level 0 have $64 \times 64 \times 3 = 12,288$ numbers, while Level 3 patches have $8 \times 8 \times 3 = 192$ numbers. You cannot store them in a single rectangular matrix without ragged padding.
Grouping them into a dictionary allows the GPU to run **one batched matrix multiplication per level**, perfectly matching hardware tensor dimensions.

---

#### A.3.9 Grouped Linear Projections (GEMMs)

Once patches are grouped by level, the `ZAxisFusionBridge` converts them into the unified embedding dimension $D = 768$ using **General Matrix Multiplies (GEMMs)**:

```
Level 0:  [B,  20, 12288]  x  [12288, 768]  --->  [B,  20, 768]  (1 Batched GEMM)
Level 1:  [B, 160,  3072]  x  [ 3072, 768]  --->  [B, 160, 768]  (1 Batched GEMM)
Level 2:  [B,  60,   768]  x  [  768, 768]  --->  [B,  60, 768]  (1 Batched GEMM)
Level 3:  [B,  16,   192]  x  [  192, 768]  --->  [B,  16, 768]  (1 Batched GEMM)
```

Instead of running 256 individual projection operations in a slow Python loop, the GPU executes **exactly 4 large, contiguous, hardware-accelerated GEMMs** on its Tensor Cores, followed by a single concatenation along the sequence dimension:
$$\mathbf{T}_{\text{projected}} = \text{Concat}(\mathbf{T}_0, \mathbf{T}_1, \mathbf{T}_2, \mathbf{T}_3) \in \mathbb{R}^{B \times 256 \times 768}$$

---

#### A.3.10 2D Continuous Spatial Embeddings (Normalized Sinusoids)

In standard ViTs, patches sit on a rigid $14 \times 14$ grid, so models use a simple lookup table with 196 discrete learnable vectors (`pos_embed[0]` through `pos_embed[195]`).

In QuadTree tokenization, **patches do not sit on a fixed grid**: an $8 \times 8$ Level 3 patch can appear at any continuous coordinate $(x, y) \in [0.0, 1.0]$. A discrete table cannot represent arbitrary continuous coordinates.

#### The Continuous Fourier / Sinusoidal Formulation
We map continuous coordinates $(x_i, y_i) \in [0, 1]^2$ into multi-frequency sinusoidal wave functions (analogous to NeRF positional encodings and Vaswani transformers):

$$\mathbf{E}_{\text{spatial}}(x, y) = \left[ \sin\left(\frac{x}{10000^{2j/d_s}}\right), \cos\left(\frac{x}{10000^{2j/d_s}}\right), \sin\left(\frac{y}{10000^{2j/d_s}}\right), \cos\left(\frac{y}{10000^{2j/d_s}}\right) \right]_{j=0}^{d_s / 4 - 1}$$

- Low frequencies encode global image quadrants (top-left vs. bottom-right).
- High frequencies encode precise millimeter-level spatial offsets.
- This gives every token an exact, continuous mathematical fingerprint of its physical location in the image.

---

#### A.3.11 1D Discrete Scale Embeddings ($Z$-Scale Axis)

While 2D spatial embeddings tell the model **where** a patch is located in $(x, y)$, they do not tell the model **how much it has been magnified**.

A $16 \times 16$ pixel region from a Level 3 patch contains microscopic details, whereas a $16 \times 16$ region inside a Level 0 patch contains macroscopic scene elements.

#### The $Z$-Scale Embedding
We introduce an explicit **scale axis embedding**:
$$\mathbf{E}_{\text{scale}} \in \mathbb{R}^{4 \times 768}$$
A dedicated learnable vector is assigned to each discrete scale level $z \in \{0, 1, 2, 3\}$:
- $\mathbf{e}_{\text{scale}}^{(0)}$: Identifies coarse $64 \times 64$ tokens.
- $\mathbf{e}_{\text{scale}}^{(1)}$: Identifies medium $32 \times 32$ tokens.
- $\mathbf{e}_{\text{scale}}^{(2)}$: Identifies fine $16 \times 16$ tokens.
- $\mathbf{e}_{\text{scale}}^{(3)}$: Identifies microscopic $8 \times 8$ tokens.

#### The Complete Token Assembly
Every token entering the Transformer is the sum of its projected visual content, its continuous 2D position, and its discrete 1D scale tag:
$$\mathbf{t}_i = \mathbf{t}_{\text{proj}}^{(i)} + \mathbf{E}_{\text{spatial}}(x_i, y_i) + \mathbf{E}_{\text{scale}}(z_i)$$
The Transformer attention heads can now attend based on **content** ("find feather patterns"), **location** ("look near the top of the head"), and **scale** ("compare wide overview with microscopic detail").
