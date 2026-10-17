"""Usage: python analysis/diag_content_flow.py [checkpoint.pt or imagenet] [n_images]
Where does image content get lost? Loads a CUB SSL checkpoint and measures,
for a batch of test images, how image-specific the representation is at each stage."""
import sys, os
CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/cub/jepa_cub_latest.pt"
N_IMG = int(sys.argv[2]) if len(sys.argv) > 2 else 24
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
sys.path.insert(0, REPO); os.chdir(REPO)
import torch, torch.nn.functional as F
from vit_pytorch.vit import ViT
from quadtree_jepa import QuadtreeJEPA
from train_and_evaluate_cub import CUB200Dataset, DATA_DIR

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
vit = ViT(dim=768, depth=12, heads=12, mlp_dim=3072, dim_head=64, dropout=0.1, drop_path_rate=0.1, qkv_bias=True)
if CKPT == "imagenet":   # baseline: ImageNet blocks + fresh random bridge, no SSL
    from vit_pytorch.vit import load_pretrained_vit_weights
    load_pretrained_vit_weights(vit)
m = QuadtreeJEPA(vit, embed_dim=768, target_budget=256)
if CKPT != "imagenet":
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    m.load_state_dict(sd.get("model_state_dict", sd))
m.to(dev).eval()

ds = CUB200Dataset(DATA_DIR, is_train=False, force_eval_transform=True)
idx = torch.linspace(0, len(ds) - 1, N_IMG).long().tolist()   # spread across classes
imgs = torch.stack([ds[i][0] for i in idx]).to(dev)

def img_cos(x):            # x: (B, D) -> mean off-diagonal cosine between images
    g = F.normalize(x.float(), dim=-1); B = g.shape[0]
    return ((g @ g.T).sum().item() - B) / (B * (B - 1))

def rel_resid(x):          # size of image-specific part relative to the shared part
    x = x.float(); return ((x - x.mean(0)).norm() / x.mean(0).norm().clamp_min(1e-8) / x.shape[0] ** 0.5).item()

br = m.z_bridge
C_list, P_list = [], []
with torch.no_grad():
    for im in imgs:
        pbl, pos = m.tokenizer(im)
        C = br.embed_content(pbl)                        # content part
        P = br.pos_gain * br.pos_embed(pos)              # position part, as added in forward()
        C_list.append(C); P_list.append(P)
    C = torch.stack(C_list); P = torch.stack(P_list); X = C + P                     # (B, 256, D)
    rms = lambda t: t.float().pow(2).mean().sqrt().item()
    print(f"token RMS   content={rms(C):.3f}  pos2d+scale={rms(P):.3f}  (scale_embed RMS={rms(br.scale_embed.weight):.3f})")

    enc = m.context_encoder
    E_full = enc(X); E_pos = enc(P); E_cont = enc(C)
    T_full = F.layer_norm(m.target_encoder(X), (X.shape[-1],))
    print("\nimage-specificity of mean-pooled features (img_cos -> 1.0 means all images identical)")
    for name, t in [("bridge content only", C), ("bridge output (content+pos)", X),
                    ("encoder(content+pos)", E_full), ("encoder(content only)", E_cont),
                    ("encoder(pos only)", E_pos), ("teacher(content+pos)", T_full)]:
        pooled = t.mean(1)
        print(f"  {name:30s} img_cos={img_cos(pooled):.4f}  resid/shared={rel_resid(pooled):.4f}")
    tok_sim = F.cosine_similarity(E_full.float(), E_pos.float(), dim=-1).mean().item()
    print(f"\nper-token cos( encoder(content+pos), encoder(pos only) ) = {tok_sim:.4f}  (~1.0 => encoder ignores content)")
    feats = m.extract_features_batch(imgs)
    print(f"probe features (extract_features_batch) img_cos={img_cos(feats):.4f}")
