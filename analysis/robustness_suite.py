"""
Behavioural test suite for fine-tuned CUB classifiers: does the model use the bird, and which parts?

Usage:
  python analysis/robustness_suite.py examples                       # save an example grid of every condition
  python analysis/robustness_suite.py run <run_folder> <tokenizer>   # evaluate a fine-tuned run, e.g.
  python analysis/robustness_suite.py run c1_dino_uniform_ft uniform
  python analysis/robustness_suite.py run c2b_dino_quadtree_ft_full quadtree

Conditions (all built at the image's original resolution, then the normal 504px eval transform):
  original           untouched test image
  bird_only          background filled with the dataset mean colour (segmentation mask)
  swapped_bg         this bird (segmentation) pasted onto another test image of a different species,
                     whose own bird box is blanked; also records whether the prediction is the donor's
  habitat_box        bird bounding box blanked: scene only, no shape
  habitat_silhouette bird silhouette blanked: scene + outline, no appearance
  mask_<part>        square on one part (beak, eyes, crown, throat, breast_belly, wings, legs, tail);
                     side = 20% of sqrt(bird box area); only images where that part is visible
  ctrl_background    same-size square at a random spot outside the bird box (one per image)
  ctrl_bird          same-size square at a random spot on the bird (segmentation)
Metrics: top-1, top-5, group accuracy (group = last word of the class name, e.g. Gull, Sparrow);
part conditions report the paired drop vs original on the same images.
Masks: CUB-200-2011 Segmentations (data.caltech.edu record 20097, CC-BY), pixel = bird if >= 128.
"""
import os, sys, random
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

ROOT = os.path.join("data", "cub_200_2011", "CUB_200_2011")
SEG_ROOT = os.path.join("data", "cub_200_2011", "segmentations")
MEAN_RGB = np.array([0.485, 0.456, 0.406]) * 255.0
PART_GROUPS = {"beak": [2], "eyes": [7, 11], "crown": [5, 6], "throat": [15], "breast_belly": [3, 4],
               "wings": [9, 13], "legs": [8, 12], "tail": [14]}
EVAL_TF = T.Compose([T.Resize((504, 504), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(),
                     T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def load_annotations():
    rd = lambda f: [l.split() for l in open(os.path.join(ROOT, f))]
    id_path = {i: p for i, p in rd("images.txt")}
    split = {i: s for i, s in rd("train_test_split.txt")}
    label = {i: int(c) - 1 for i, c in rd("image_class_labels.txt")}
    classes = {int(i) - 1: n for i, n in rd("classes.txt")}
    box = {i: tuple(map(float, r)) for i, *r in rd("bounding_boxes.txt")}
    parts = {}
    for i, pid, x, y, vis in rd(os.path.join("parts", "part_locs.txt")):
        if vis == "1":
            parts.setdefault(i, {})[int(pid)] = (float(x), float(y))
    test_ids = [i for i in id_path if split[i] == "0"]
    return id_path, label, classes, box, parts, test_ids


def group_of(class_name):
    return class_name.split(".", 1)[1].split("_")[-1].lower()


class SuiteDataset(Dataset):
    def __init__(self, ann, condition, ids, seed=0):
        self.id_path, self.label, self.classes, self.box, self.parts, _ = ann
        self.condition, self.ids, self.seed = condition, ids, seed
        self.by_class = {}                      # swap donors come from the full test set, not just `ids`
        for i in ann[5]:
            self.by_class.setdefault(self.label[i], []).append(i)

    def __len__(self):
        return len(self.ids)

    def _load(self, i):
        rel = self.id_path[i]
        img = np.array(Image.open(os.path.join(ROOT, "images", rel)).convert("RGB")).astype(np.float32)
        seg = Image.open(os.path.join(SEG_ROOT, rel[:-4] + ".png")).convert("L")
        if seg.size != (img.shape[1], img.shape[0]):
            seg = seg.resize((img.shape[1], img.shape[0]), Image.NEAREST)
        return img, np.array(seg) >= 128

    def _square(self, img, cx, cy, side):
        H, W = img.shape[:2]
        x0, x1 = int(max(0, cx - side / 2)), int(min(W, cx + side / 2))
        y0, y1 = int(max(0, cy - side / 2)), int(min(H, cy + side / 2))
        img[y0:y1, x0:x1] = MEAN_RGB
        return img

    def build(self, idx):
        """Returns (manipulated image as uint8 HxWx3, label, donor_label or -1)."""
        i = self.ids[idx]
        rng = random.Random(self.seed * 1_000_003 + int(i))
        img, bird = self._load(i)
        bx, by, bw, bh = self.box[i]
        side = 0.2 * (bw * bh) ** 0.5
        c, donor = self.condition, -1
        if c == "bird_only":
            img[~bird] = MEAN_RGB
        elif c == "habitat_box":
            img[int(by):int(by + bh), int(bx):int(bx + bw)] = MEAN_RGB
        elif c == "habitat_silhouette":
            img[bird] = MEAN_RGB
        elif c == "swapped_bg":
            # Background = the largest bird-free strip (left/right/top/bottom of the donor's bird box)
            # of a random test image of another species, stretched to full size: natural habitat with
            # no donor bird and no blank rectangle. Donors whose largest strip is < 25% of the image
            # are skipped (up to 30 tries).
            other_classes = [k for k in self.by_class if k != self.label[i]]
            for _ in range(30):
                d = rng.choice(self.by_class[rng.choice(other_classes)])
                dimg, _ = self._load(d)
                Hd, Wd = dimg.shape[:2]
                dx, dy, dw, dh = self.box[d]
                strips = [(0, 0, int(dx), Hd), (int(dx + dw), 0, Wd, Hd),            # (x0, y0, x1, y1)
                          (0, 0, Wd, int(dy)), (0, int(dy + dh), Wd, Hd)]
                x0, y0, x1, y1 = max(strips, key=lambda s: max(0, s[2] - s[0]) * max(0, s[3] - s[1]))
                if (x1 - x0) * (y1 - y0) >= 0.25 * Hd * Wd:
                    break
            donor = self.label[d]
            bg = Image.fromarray(dimg[y0:y1, x0:x1].astype(np.uint8)).resize((img.shape[1], img.shape[0]),
                                                                              Image.BILINEAR)
            bg = np.array(bg).astype(np.float32)
            bg[bird] = img[bird]
            img = bg
        elif c.startswith("mask_"):
            for pid in PART_GROUPS[c[5:]]:
                if pid in self.parts.get(i, {}):
                    img = self._square(img, *self.parts[i][pid], side)
        elif c == "ctrl_background":
            H, W = img.shape[:2]
            for _ in range(50):                                          # a spot whose square avoids the box
                cx, cy = rng.uniform(side / 2, W - side / 2), rng.uniform(side / 2, H - side / 2)
                if (cx + side / 2 < bx or cx - side / 2 > bx + bw or cy + side / 2 < by or cy - side / 2 > by + bh):
                    img = self._square(img, cx, cy, side)
                    break
            else:
                donor = -2                                               # no room: excluded from this control
        elif c == "ctrl_bird":
            ys, xs = np.nonzero(bird)
            if len(xs):
                k = rng.randrange(len(xs))
                img = self._square(img, xs[k], ys[k], side)
        return np.clip(img, 0, 255).astype(np.uint8), self.label[i], donor

    def __getitem__(self, idx):
        im, y, donor = self.build(idx)
        return EVAL_TF(Image.fromarray(im)), y, donor


def save_examples(path="plots/robustness_examples.png", n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ann = load_annotations()
    ids = random.Random(1).sample(ann[5], n)
    conds = ["original", "bird_only", "swapped_bg", "habitat_box", "habitat_silhouette",
             "mask_beak", "mask_eyes", "mask_wings", "ctrl_background", "ctrl_bird"]
    fig, axes = plt.subplots(n, len(conds), figsize=(2.2 * len(conds), 2.3 * n))
    for r, i in enumerate(ids):
        for c_i, c in enumerate(conds):
            im, _, _ = SuiteDataset(ann, c, [i]).build(0)
            ax = axes[r, c_i]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(c, fontsize=8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()
    print("saved", path)


def build_classifier(run_folder, tokenizer):
    from vit_pytorch.vit import ViT, load_pretrained_vit_weights, vit_kwargs_from_timm
    from quadtree_jepa import QuadtreeJEPA, QuadtreeClassifier
    name = "vit_base_patch14_dinov2.lvd142m"
    kw = vit_kwargs_from_timm(name)                                   # LayerScale + eps 1e-6 (--match_norm_eps)
    vit = load_pretrained_vit_weights(ViT(dim=768, depth=12, heads=12, mlp_dim=3072, dim_head=64,
                                          dropout=0.0, drop_path_rate=0.1, qkv_bias=True, **kw), name)
    m = QuadtreeJEPA(vit, embed_dim=768, target_budget=256, tokenizer=tokenizer)
    m.init_bridge_from_timm(name, image_size=504)
    clf = QuadtreeClassifier(m, num_classes=200)
    sd = torch.load(os.path.join("checkpoints", "cub", run_folder, "cub_finetuned_best.pt"), map_location="cpu")
    clf.load_state_dict(sd)                                           # strict: architecture must match exactly
    return clf


@torch.no_grad()
def evaluate(clf, ann, condition, ids, device):
    loader = DataLoader(SuiteDataset(ann, condition, ids), batch_size=20, num_workers=4, persistent_workers=False)
    preds, labels, donors, top5 = [], [], [], []
    for x, y, d in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = clf(x.to(device)).float()
        preds.append(logits.argmax(1).cpu()); top5.append(logits.topk(5, 1).indices.cpu())
        labels.append(y); donors.append(d)
    return torch.cat(preds), torch.cat(labels), torch.cat(donors), torch.cat(top5)


def run(run_folder, tokenizer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann = load_annotations()
    _, label, classes, _, parts, test_ids = ann
    groups = {k: group_of(v) for k, v in classes.items()}
    clf = build_classifier(run_folder, tokenizer).to(device).eval()
    print(f"\n=== {run_folder} ({tokenizer}) — {len(test_ids)} test images ===", flush=True)

    res = {}
    def report(cond, ids, base=None):
        p, y, d, t5 = evaluate(clf, ann, cond, ids, device)
        keep = d != -2
        p, y, d, t5 = p[keep], y[keep], d[keep], t5[keep]
        top1 = (p == y).float().mean().item() * 100
        top5 = (t5 == y[:, None]).any(1).float().mean().item() * 100
        grp = np.mean([groups[a] == groups[b] for a, b in zip(p.tolist(), y.tolist())]) * 100
        line = f"{cond:20s} n={len(y):5d}  top1 {top1:6.2f}  top5 {top5:6.2f}  group {grp:6.2f}"
        if cond == "swapped_bg":
            line += f"  | predicted donor species {(p == d).float().mean().item() * 100:5.2f}%"
        if base is not None:
            b = base[torch.tensor([test_ids.index(i) for i in ids])][keep]
            line += f"  | paired drop vs original {(b == y).float().mean().item() * 100 - top1:+.2f} pts"
        print(line, flush=True)
        res[cond] = top1
        return p

    base_pred = report("original", test_ids)
    for cond in ["bird_only", "swapped_bg", "habitat_box", "habitat_silhouette"]:
        report(cond, test_ids)
    for part, pids in PART_GROUPS.items():
        ids = [i for i in test_ids if any(pid in parts.get(i, {}) for pid in pids)]
        report(f"mask_{part}", ids, base=base_pred)
    for cond in ["ctrl_background", "ctrl_bird"]:
        report(cond, test_ids, base=base_pred)


if __name__ == "__main__":
    if sys.argv[1] == "examples":
        save_examples()
    else:
        run(sys.argv[2], sys.argv[3])
