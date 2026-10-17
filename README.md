# QuadTree-JEPA: Adaptive Quadtree Tokens for Vision Transformers

A Vision Transformer usually splits every image into the same uniform grid of patches. This project instead gives each image an **adaptive quadtree token budget**:
- A small, frozen "glimpse" ViT decides where to look.
- Patches covering the object, and especially its discriminative parts, are split into fine tokens.
- Background stays coarse.

The tokens are embedded into a pretrained DINOv2 ViT-B through a bridge that **folds the patch embedding**, so the pretrained backbone can read variable-size patches without retraining it from scratch. The repository also contains the JEPA self-supervised pre-training path the project started from.

Benchmark: **CUB-200-2011** fine-grained bird classification (200 species).

## Results (CUB-200-2011, fine-tuned DINOv2-B, test set)

All runs share one recipe: 15 epochs, best epoch selected on a 600-image validation split taken from train, test evaluated once with a single view. Means are over 2 seeds unless noted.

| Tokenizer | Tokens | GMACs (incl. glimpse) | Test top-1 (seed 1 / seed 2) | **Mean** |
|---|---|---|---|---|
| Uniform 10×10 | 100 | 9.0 | 84.76 / 85.71 | 85.24 |
| **Attention-guided quadtree** (ViT-S/14 glimpse @168px) | 100 | 12.4 | 88.54 / 88.49 | **88.52** |
| Uniform 12×12 (compute-matched) | 144 | ~13.2 | 87.80 / 88.06 | 87.93 |
| Uniform 16×16 (1 run) | 256 | 23.65 | 89.09 | 89.09 |

- **Same token count:** +3.28 points over uniform-100.
- **Same compute:** +0.59 over uniform-144. This is modest: validation favours uniform-144, and a single run's test standard error is about 0.4 points.
- **vs. 256 tokens:** within 0.6 points of uniform-256 at about half the compute.

**Behavioural checks:** at 100 tokens, 98% of the fine tokens land on the bird and 53% on the head, which covers 6.6% of the image (`analysis/diag_bird_focus.py`). Background-swap and part-masking tests are in `analysis/robustness_suite.py`.

Full experimental history, including negative results, is in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md). For how the system works, start with [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md).

## Repository layout

```
├── quadtree_jepa.py            # Core: tokenizers, Z-axis fusion bridge, JEPA model, classifier, batched tokens
├── adaptive_tokenizer.py       # Greedy score-driven quadtree (variance / pixelblur / feature / attention scorers)
├── train_and_evaluate_cub.py   # Main CUB-200 entry point: SSL pre-training, frozen probe, fine-tuning
├── train_and_evaluate_jepa.py  # Plant-pathology pipeline (earlier phase of the project)
├── vit_pytorch/                # Vendored lucidrains/vit-pytorch (MIT), with LayerScale + attention-bias support in vit.py
├── analysis/                   # Diagnostics: bird/head focus, robustness suite, bridge transfer, epoch selection, summaries
├── scripts/                    # Dataset downloaders, GPU monitor
├── legacy/                     # Plant-era / pre-DINOv2 scripts, kept for reference (not re-validated)
├── tests/                      # Upstream vit-pytorch unit test
├── docs/                       # RESEARCH_LOG.md, LEARNING_GUIDE.md, RESEARCH_AGENT_PROMPT.md, project dossier (.docx)
├── preprint/                   # LaTeX draft (main.tex, references.bib)
├── logs/                       # Training / evaluation logs for the reported runs (UTF-16, written by PowerShell Tee-Object)
├── plots/                      # Figures
├── data/                       # Datasets (git-ignored)
└── checkpoints/                # Model weights and feature caches (git-ignored)
```

Run every script from the **repository root**. Scripts in `analysis/` and `legacy/` locate the root themselves.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt   # install a CUDA build of torch first if pip picks a CPU one
.venv\Scripts\python scripts\download_cub_dataset.py
```

The robustness suite also needs the CUB segmentation masks (Caltech data record 20097), extracted to `data/cub_200_2011/segmentations/`.

Developed on Windows 11 with an RTX 4060 Laptop GPU (8 GB), using PyTorch 2.x and bf16 autocast.

## Reproducing the main result

Run the attention-guided arm, 100 tokens, seed 1:

```powershell
.venv\Scripts\python -u train_and_evaluate_cub.py --pretrained_model vit_base_patch14_dinov2.lvd142m `
  --eval_only --finetune --skip_probe --match_norm_eps --dropout 0.0 --drop_path 0.1 `
  --finetune_epochs 15 --ft_warmup_epochs 2 --patience 0 --batch_size 20 --num_workers 4 --seed 1 `
  --tokenizer greedy --scorer attention --token_budget 100 `
  --glimpse_model vit_small_patch14_reg4_dinov2.lvd142m --glimpse_size 168 `
  --run_name d_attn100_s1
```

For the uniform baselines, replace the tokenizer flags with `--tokenizer uniform --token_budget 100` (or `144`, `256`). See `python train_and_evaluate_cub.py --help` for SSL pre-training, frozen probes, distillation and the other ablations.

## Preprint

`preprint/main.tex` and `references.bib` are an **outdated draft**. They describe the September plant-pathology system and its 90.65% plant result, which came from older code. The draft does not yet reflect the CUB results above, and needs rewriting before use.

To compile it:
- **Overleaf:** upload both files.
- **Locally:**
  ```bash
  cd preprint
  pdflatex main
  bibtex main
  pdflatex main
  pdflatex main
  ```

## Licence

- **This project:** MIT, see [LICENSE](LICENSE).
- **`vit_pytorch/`:** based on [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch), © 2020 Phil Wang, MIT. Its licence is kept at [vit_pytorch/LICENSE](vit_pytorch/LICENSE).
