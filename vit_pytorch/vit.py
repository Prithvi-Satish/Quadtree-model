import torch
from torch import nn
from torch.nn import Module, ModuleList
import torch.nn.functional as F

from einops import rearrange
from einops.layers.torch import Rearrange

# helpers
def pair(t):
    return t if isinstance(t, tuple) else (t, t)


# ─────────────────────────────────────────────────────────────────────────────
#  DropPath (Stochastic Depth) — V4 addition
#  Randomly drops entire residual branches during training.
#  At test/eval time (self.training=False) it's a pure identity — zero cost.
#
#  Why DropPath and NOT standard Dropout:
#    Dropout zeroes individual activations → partial information remains.
#    DropPath zeroes the ENTIRE residual contribution of one block → forces
#    the network to route information through other layers → implicit ensemble
#    of models of varying depth → strongest regularizer for small datasets.
#
#  NOTE: target_encoder is set to eval() during SSL → DropPath inactive on
#  target → targets remain deterministic → NO conflict with JEPA SSL signal.
# ─────────────────────────────────────────────────────────────────────────────
class DropPath(Module):
    """Stochastic depth — drop entire residual path with probability drop_prob."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob   = 1.0 - self.drop_prob
        # shape: (B, 1, 1, ...) — same as x but all spatial/token dims = 1
        shape       = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        # Bernoulli mask — scale up to keep expected magnitude
        output = x * (random_tensor < keep_prob).float() / keep_prob
        return output


class LayerScale(Module):
    """Per-channel learned scale on a residual branch (CaiT / DINOv2). Off unless init_values is set."""
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class FeedForward(Module):
    def __init__(self, dim, hidden_dim, dropout=0., drop_path=0., layer_scale_init=None, norm_eps=1e-5):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim, eps=norm_eps),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
        self.ls = LayerScale(dim, layer_scale_init) if layer_scale_init is not None else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        return self.drop_path(self.ls(self.net(x)))


class Attention(Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., drop_path=0., qkv_bias=True,
                 layer_scale_init=None, norm_eps=1e-5):
        super().__init__()
        inner_dim    = dim_head * heads
        project_out  = not (heads == 1 and dim_head == dim)

        self.heads   = heads
        self.scale   = dim_head ** -0.5

        self.norm    = nn.LayerNorm(dim, eps=norm_eps)
        self.attend  = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv  = nn.Linear(dim, inner_dim * 3, bias=qkv_bias)
        self.to_out  = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

        self.ls = LayerScale(dim, layer_scale_init) if layer_scale_init is not None else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, attn_bias=None):
        """attn_bias: optional (B, N) additive bias on attention logits per KEY token, e.g. log(token
        size) for proportional attention (ToMe, Bolya et al. ICLR 2023). None = standard attention."""
        residual = x
        x   = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        drop_p = self.dropout.p if self.training else 0.0
        mask = None if attn_bias is None else attn_bias[:, None, None, :].to(q.dtype)   # (B,1,1,N)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop_p)
        out  = rearrange(out, 'b h n d -> b n (h d)')
        return self.drop_path(self.ls(self.to_out(out)))


class Transformer(Module):
    """
    ViT Transformer with per-layer DropPath (stochastic depth).

    drop_path_rate: total drop rate for the DEEPEST layer.
    Intermediate layers use linear interpolation from 0 → drop_path_rate.
    This is the standard DeiT/DINO stochastic depth schedule.

    layer_scale_init: if set, every residual branch gets a LayerScale (needed for DINOv2).
    norm_eps: LayerNorm epsilon (timm ViTs use 1e-6; default 1e-5 keeps older checkpoints identical).

    return_layer_outputs=True: returns a list of (B, N, D) tensors,
    one per layer (after LayerNorm), for multi-layer feature readout.
    """
    def __init__(self, dim, depth, heads, dim_head, mlp_dim,
                 dropout=0., drop_path_rate=0.0, qkv_bias=True,
                 layer_scale_init=None, norm_eps=1e-5):
        super().__init__()
        self.norm   = nn.LayerNorm(dim, eps=norm_eps)
        self.layers = ModuleList([])

        # Linear stochastic depth schedule: 0 → drop_path_rate
        dpr = [drop_path_rate * i / max(depth - 1, 1) for i in range(depth)]

        for i in range(depth):
            self.layers.append(ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head,
                          dropout=dropout, drop_path=dpr[i], qkv_bias=qkv_bias,
                          layer_scale_init=layer_scale_init, norm_eps=norm_eps),
                FeedForward(dim, mlp_dim, dropout=dropout, drop_path=dpr[i],
                            layer_scale_init=layer_scale_init, norm_eps=norm_eps)
            ]))

    def forward(self, x, return_layer_outputs=False, attn_bias=None):
        outputs = []
        for attn, ff in self.layers:
            x = attn(x, attn_bias) + x      # DropPath inside attn.forward()
            x = ff(x) + x        # DropPath inside ff.forward()
            if return_layer_outputs:
                outputs.append(self.norm(x).clone())

        if return_layer_outputs:
            return outputs        # list of (B, N, D), length = depth
        return self.norm(x)


class ViT(Module):
    """
    Vision Transformer backbone — V5 (Pre-trained support).
    Added: DropPath (stochastic depth), return_layer_outputs, qkv_bias, LayerScale.

    Parameters
    ----------
    dim             : token embedding dimension (768)
    depth           : number of transformer layers (12)
    heads           : number of attention heads (12)
    mlp_dim         : FFN hidden dimension (3072 standard)
    dim_head        : per-head dimension (64), heads*dim_head should == dim
    dropout         : attention + FFN dropout (0.1)
    emb_dropout     : input token dropout (0.0)
    drop_path_rate  : stochastic depth max rate (0.1 recommended for depth=12)
    qkv_bias        : whether QKV projections have bias (True for ImageNet ViTs)
    layer_scale_init: LayerScale init value, None = no LayerScale (DINOv2 needs it)
    norm_eps        : LayerNorm epsilon (see vit_kwargs_from_timm)
    """
    def __init__(self, *, dim=768, depth=12, heads=12, mlp_dim=3072,
                 dim_head=64, dropout=0., emb_dropout=0., drop_path_rate=0.0,
                 qkv_bias=True, layer_scale_init=None, norm_eps=1e-5):
        super().__init__()
        self.dropout     = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim,
                                       dropout=dropout,
                                       drop_path_rate=drop_path_rate,
                                       qkv_bias=qkv_bias,
                                       layer_scale_init=layer_scale_init,
                                       norm_eps=norm_eps)

    def forward(self, tokens, return_layer_outputs=False, attn_bias=None):
        x = self.dropout(tokens)
        return self.transformer(x, return_layer_outputs=return_layer_outputs, attn_bias=attn_bias)


def vit_kwargs_from_timm(model_name):
    """
    Architecture options a timm checkpoint needs in this ViT: LayerScale if its blocks have
    `ls1.gamma` (DINOv2), and its LayerNorm epsilon. Builds the timm model without weights.
    """
    import timm
    src = timm.create_model(model_name, pretrained=False, num_classes=0)
    has_ls = hasattr(src.blocks[0], 'ls1') and hasattr(src.blocks[0].ls1, 'gamma')
    return {'layer_scale_init': 1e-5 if has_ls else None, 'norm_eps': src.norm.eps}


def load_pretrained_vit_weights(vit_model, model_name='vit_base_patch16_224'):
    """
    Loads pre-trained Transformer weights from timm into ViT: every block (LayerNorms, QKV,
    attention projection, MLP, LayerScale when present) and the final norm.

    Fails loudly: raises if any source block / final-norm tensor is left unmapped (e.g. DINOv2
    LayerScale with a ViT built without layer_scale_init) or any destination transformer tensor
    is left unloaded. Previously unmatched keys were silently ignored.
    """
    try:
        import timm
    except ImportError:
        raise ImportError("timm is required to load pre-trained ViT weights. Run: pip install timm")

    print(f"Loading pre-trained weights from '{model_name}'...")
    src_model = timm.create_model(model_name, pretrained=True, num_classes=0)
    src_sd = src_model.state_dict()
    dst_sd = vit_model.state_dict()

    pairs = {}   # destination key -> source key
    depth = len(vit_model.transformer.layers)
    for i in range(depth):
        a, f, b = f'transformer.layers.{i}.0', f'transformer.layers.{i}.1', f'blocks.{i}'
        pairs.update({
            f'{a}.norm.weight': f'{b}.norm1.weight',   f'{a}.norm.bias': f'{b}.norm1.bias',
            f'{a}.to_qkv.weight': f'{b}.attn.qkv.weight',
            f'{a}.to_out.0.weight': f'{b}.attn.proj.weight', f'{a}.to_out.0.bias': f'{b}.attn.proj.bias',
            f'{f}.net.0.weight': f'{b}.norm2.weight',  f'{f}.net.0.bias': f'{b}.norm2.bias',
            f'{f}.net.1.weight': f'{b}.mlp.fc1.weight', f'{f}.net.1.bias': f'{b}.mlp.fc1.bias',
            f'{f}.net.4.weight': f'{b}.mlp.fc2.weight', f'{f}.net.4.bias': f'{b}.mlp.fc2.bias',
        })
        if f'{a}.to_qkv.bias' in dst_sd:
            pairs[f'{a}.to_qkv.bias'] = f'{b}.attn.qkv.bias'
        if f'{a}.ls.gamma' in dst_sd:
            pairs[f'{a}.ls.gamma'] = f'{b}.ls1.gamma'
            pairs[f'{f}.ls.gamma'] = f'{b}.ls2.gamma'
    pairs['transformer.norm.weight'] = 'norm.weight'
    pairs['transformer.norm.bias']   = 'norm.bias'

    missing_src = [s for s in pairs.values() if s not in src_sd]
    if missing_src:
        raise KeyError(f"'{model_name}' lacks expected tensors, e.g. {missing_src[:3]}")
    used = set(pairs.values())
    unmapped = [k for k in src_sd if (k.startswith('blocks.') or k.startswith('norm.')) and k not in used]
    if unmapped:
        raise RuntimeError(
            f"{len(unmapped)} pretrained tensors from '{model_name}' have no destination, e.g. {unmapped[:3]}. "
            f"Build the ViT with vit_kwargs_from_timm(model_name) (DINOv2 needs layer_scale_init).")

    new_sd = {d: src_sd[s] for d, s in pairs.items()}
    msg = vit_model.load_state_dict(new_sd, strict=False)
    not_loaded = [k for k in msg.missing_keys if k.startswith('transformer.')]
    if not_loaded:
        raise RuntimeError(f"ViT tensors left unloaded: {not_loaded[:3]}")

    src_eps = getattr(src_model.norm, 'eps', None)
    if src_eps is not None and vit_model.transformer.norm.eps != src_eps:
        print(f"    note: LayerNorm eps {vit_model.transformer.norm.eps} here vs {src_eps} in '{model_name}' "
              f"(pass norm_eps from vit_kwargs_from_timm to match exactly)")
    print(f"--> Successfully transferred {len(new_sd)} pre-trained weight tensors into ViT backbone!")
    return vit_model
