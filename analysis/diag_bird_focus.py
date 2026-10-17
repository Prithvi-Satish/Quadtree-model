"""
Usage: python analysis/diag_bird_focus.py [n_images]

Where do mixed-resolution tokenizers spend their tokens: on the bird or on the background?
Uses CUB's bird bounding boxes (bounding_boxes.txt), scaled to the 504x504 eval transform.
No training. For each tokenizer, over n test images (fixed sample):
  focus ratio      = (tokens per pixel inside the bird box) / (tokens per pixel outside); uniform = 1.0
  fine-on-bird %   = share of the finest tokens (smallest patch size present) centred inside the box
  bird area %      = share of the image covered by the box (what fine-on-bird % would be by chance)
"""
import os, sys
N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 500
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from PIL import Image
from train_and_evaluate_cub import CUB200Dataset, DATA_DIR, device
from quadtree_jepa import QuadtreeTokenizer, UniformTokenizer
from adaptive_tokenizer import GreedyQuadtreeTokenizer

S = 504.0
root = DATA_DIR
id_to_path = dict(l.split() for l in open(os.path.join(root, "images.txt")))
boxes = {}
for l in open(os.path.join(root, "bounding_boxes.txt")):
    i, x, y, w, h = l.split()
    boxes[id_to_path[i]] = tuple(map(float, (x, y, w, h)))

# head box: visible beak, crown, forehead, eyes, nape, throat points (CUB part ids), +10% margin
HEAD_PARTS = {2, 5, 6, 7, 10, 11, 15}
head_pts = {}
for l in open(os.path.join(root, "parts", "part_locs.txt")):
    i, pid, x, y, vis = l.split()
    if vis == "1" and int(pid) in HEAD_PARTS:
        head_pts.setdefault(id_to_path[i], []).append((float(x), float(y)))

ds = CUB200Dataset(DATA_DIR, is_train=False, force_eval_transform=True)
g = torch.Generator().manual_seed(0)
sample = torch.randperm(len(ds), generator=g)[:N_IMG].tolist()

def default_tokenizers():
    return {
        "uniform 16x16 (256)":          UniformTokenizer(),
        "fixed-quota quadtree (256)":   QuadtreeTokenizer(),
        "greedy variance (256)":        GreedyQuadtreeTokenizer(budget=256, scorer="variance"),
        "greedy pixel-blur (256)":      GreedyQuadtreeTokenizer(budget=256, scorer="pixelblur"),
        "greedy feature (256)":         GreedyQuadtreeTokenizer(budget=256, scorer="feature").to(device),
        "greedy pixel-blur (100)":      GreedyQuadtreeTokenizer(budget=100, scorer="pixelblur"),
        "greedy feature (100)":         GreedyQuadtreeTokenizer(budget=100, scorer="feature").to(device),
}


def measure(tokenizers, sample=sample):
    stats = {k: {"in": 0.0, "out": 0.0, "fine_in": 0.0, "fine": 0.0, "fine_head": 0.0, "fine_hn": 0.0} for k in tokenizers}
    area_in_total = area_total = 0.0
    head_area = head_imgs = 0.0

    with torch.no_grad():
        for n, i in enumerate(sample):
            path, _ = ds.samples[i]
            rel = os.path.relpath(path, os.path.join(root, "images")).replace("\\", "/")
            bx, by, bw, bh = boxes[rel]
            with Image.open(path) as im:
                W, H = im.size
            x0, y0, x1, y1 = bx * S / W, by * S / H, (bx + bw) * S / W, (by + bh) * S / H
            a_in = (x1 - x0) * (y1 - y0)
            area_in_total += a_in; area_total += S * S
            hp = head_pts.get(rel, [])
            if len(hp) >= 2:
                mg = 0.1 * (bw * bh) ** 0.5
                hx0, hx1 = (min(p_[0] for p_ in hp) - mg) * S / W, (max(p_[0] for p_ in hp) + mg) * S / W
                hy0, hy1 = (min(p_[1] for p_ in hp) - mg) * S / H, (max(p_[1] for p_ in hp) + mg) * S / H
                hx0, hy0, hx1, hy1 = max(hx0, 0), max(hy0, 0), min(hx1, S), min(hy1, S)
                head_area += (hx1 - hx0) * (hy1 - hy0) / (S * S); head_imgs += 1
            else:
                hx0 = None
            img = ds[i][0].to(device)
            for name, tok in tokenizers.items():
                _, pos = tok(img)
                pos = pos.float().cpu()
                if "uniform" in name:
                    side = torch.full((pos.shape[0],), 32.0)
                else:
                    side = 64.0 / (2.0 ** pos[:, 2])
                cx, cy = pos[:, 0] + side / 2, pos[:, 1] + side / 2
                keep = (cx < S) & (cy < S)                     # ignore tokens centred in the padding strip
                inside = keep & (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
                fine = keep & (side == side[keep].min())
                st = stats[name]
                st["in"] += inside.sum().item(); st["out"] += (keep & ~inside).sum().item()
                st["fine_in"] += (fine & inside).sum().item(); st["fine"] += fine.sum().item()
                if hx0 is not None:
                    on_head = (cx >= hx0) & (cx < hx1) & (cy >= hy0) & (cy < hy1)
                    st["fine_head"] += (fine & on_head).sum().item(); st["fine_hn"] += fine.sum().item()
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(sample)} images", flush=True)

    bird_area = area_in_total / area_total
    print(f"\nimages: {len(sample)} | mean bird-box area: {100 * bird_area:.1f}% of the image\n")
    print(f"head box (images with >= 2 visible head parts): {100 * head_area / max(head_imgs, 1):.1f}% of the image on average\n")
    print(f"{'tokenizer':30s} {'focus ratio':>12s} {'tokens on bird':>15s} {'fine-on-bird':>13s} {'fine-on-head':>13s}")
    for name, st in stats.items():
        dens_in = st["in"] / area_in_total
        dens_out = st["out"] / (area_total - area_in_total)
        share_in = st["in"] / (st["in"] + st["out"])
        fine_share = st["fine_in"] / max(st["fine"], 1)
        head_share = st["fine_head"] / max(st["fine_hn"], 1)
        print(f"{name:30s} {dens_in / dens_out:12.2f} {100 * share_in:14.1f}% {100 * fine_share:12.1f}% {100 * head_share:12.1f}%")


if __name__ == "__main__":
    measure(default_tokenizers())
