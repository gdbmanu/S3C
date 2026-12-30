import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from copy import deepcopy

from s3c.data.transforms import FLAT_KEEP_FRACTIONS


class ViTBlockWithYFull(nn.Module):
    def __init__(self, blk, patch_only=False):
        super().__init__()
        # patch_only : le token y ne lit que les patch tokens (pas le CLS) dans la cross-attention
        self.patch_only = patch_only
        # detach_kv : tokens image lus par la cross-attention détachés (le gradient du token y ne remonte
        # pas dans le flux image) ; simple attribut, False par défaut (comportement d'origine)
        self.detach_kv = False

        # --- Image branch (identique au ViT original)
        self.norm1_x = blk.norm1
        self.norm2_x = blk.norm2
        self.attn_x = blk.attn
        self.mlp_x = blk.mlp

        # --- Y branch (copie explicite)
        self.norm1_y = deepcopy(blk.norm1)
        self.norm2_y = deepcopy(blk.norm2)
        self.mlp_y   = deepcopy(blk.mlp)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=blk.attn.num_heads * blk.attn.head_dim, #blk.attn.embed_dim,
            num_heads=blk.attn.num_heads,
            batch_first=True
        )

    def forward(self, x, y):
        """
        x : (B, N, D)   — image tokens
        y : (B, K, D)   — K position tokens  (K=1 pour single view)
        """

        # ======================================================
        # Image stream (strict ViT)
        # ======================================================

        x = x + self.attn_x(self.norm1_x(x))

        x = x + self.mlp_x(self.norm2_x(x))

        # ======================================================
        # Y stream (cross-attention + MLP)
        # ======================================================
        y_res = y
        y = self.norm1_y(y)

        kv = x[:, 1:] if self.patch_only else x      # x[:, 0] = CLS
        if self.detach_kv:
            kv = kv.detach()
        y_attn, _ = self.cross_attn(
            query=y,
            key=kv, # !!!.detach(),
            value=kv # !!!.detach()
        )
        y = y_res + y_attn

        y = y + self.mlp_y(self.norm2_y(y))

        return x, y


def _image_stream(blk, x):
    """Flux image d'un ViTBlockWithYFull (sans le token y)."""
    x = x + blk.attn_x(blk.norm1_x(x))
    return x + blk.mlp_x(blk.norm2_x(x))


class StudentWithYPredictor(nn.Module):
    def __init__(self, vit, patch_only=False):
        """patch_only : dans chaque bloc, le token y ne lit que les patch tokens (pas le CLS).
        Simple attribut (pas de paramètre) : le state_dict est identique dans les deux cas."""
        super().__init__()
        self.patch_only = patch_only
        self.patch_embed = vit.patch_embed
        self.cls_token = vit.cls_token
        self.pos_embed = vit.pos_embed
        self.norm = vit.norm
        self.blocks = nn.ModuleList([
            ViTBlockWithYFull(blk, patch_only=patch_only) for blk in vit.blocks
        ])

        self.y_proj = nn.Linear(2, vit.embed_dim, bias=False)
        nn.init.xavier_uniform_(self.y_proj.weight)  # Initialisation soignée

        # norme spécifique pour le token Y
        self.norm_y = nn.LayerNorm(vit.embed_dim)

        # gradient checkpointing des blocs (False par défaut) : en entraînement, seules les entrées des
        # blocs sont gardées pour le backward, le reste est recalculé (moins de mémoire, ~30 % de calcul en plus)
        self.grad_checkpointing = False

    def _ckpt(self):
        return self.grad_checkpointing and self.training and torch.is_grad_enabled()

    def forward(self, x, y, layernorm=True, keep=None):
        """
        keep : None, ou LongTensor des tokens gardés (CLS = 0 inclus) après ajout du pos_embed
               (voir active_token_index) : seuls les niveaux actifs de la mosaïque sont traités.
        x : (B, 3, H, W)
        y : (B, 2)        → single view   — comportement single view
            (B, K, 2)     → K views       — prédit K vues simultanément
        
        Retourne :
            z_img  : (B, D)        — CLS token image
            z_pred : (B, D)        ou (B, K, D)  selon l'entrée
        """
        B = x.shape[0]

        # ---- tokens image ----
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        if keep is not None:
            x = x.index_select(1, keep)         # chaque token garde son propre encodage de position

        # ── token(s) Y ───────────────────────────────────────────────────
        single = y.dim() == 2                   # True si (B, 2), False si (B, K, 2)
        if single:
            y = y.unsqueeze(1)                  # (B, 1, 2)

        # y_proj s'applique sur la dernière dim → fonctionne pour (B, K, 2)
        y = self.y_proj(y)                      # (B, K, D)

        for blk in self.blocks:
            if self._ckpt():
                x, y = checkpoint(blk, x, y, use_reentrant=False)
            else:
                x, y = blk(x, y)

        if layernorm:
            x = self.norm(x)
            y = self.norm_y(y)

        z_pred = y.squeeze(1) if single else y  # (B,D) ou (B,K,D)

        return x[:, 0], z_pred

    def forward_cls(self, x, layernorm=True, keep=None):
        """CLS de l'image seule (flux image des blocs, sans token y) : identique au z_img de forward,
        qui ne dépend pas de y. Utilisé pour la vue cible quand le student sert aussi de cible (SSL)."""
        B = x.shape[0]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1) + self.pos_embed
        if keep is not None:
            x = x.index_select(1, keep)
        for blk in self.blocks:
            if self._ckpt():
                x = checkpoint(_image_stream, blk, x, use_reentrant=False)
            else:
                x = _image_stream(blk, x)
        if layernorm:
            x = self.norm(x)
        return x[:, 0]


def active_token_index(level, n_side=16, n_levels=4, device=None, transform="fovea"):
    """Indices (CLS = 0 inclus) des tokens des niveaux actifs.

    fovea : même convention que FoveatedPyramidTransform(level=k) : quadrants [global | interm.] /
      [péri. | fovéal] (q = 0, 1, 2, 3), le quadrant q est actif si level >= n_levels - 1 - q :
      level 0 -> fovéal ; 1 -> + péri-fovéal ; 2 -> + intermédiaire ; 3 -> tout (= aucun token retiré).
    flat : même convention que FlatTransform(level=k) : carré central de côté
      FLAT_KEEP_FRACTIONS[level] * n_side patches (8, 12, 14, 16 pour n_side = 16).
    """
    r, c = torch.meshgrid(torch.arange(n_side), torch.arange(n_side), indexing="ij")
    r, c = r.flatten(), c.flatten()
    if transform == "flat":
        side = max(1, round(n_side * FLAT_KEEP_FRACTIONS[level]))
        lo = (n_side - side) // 2                                  # même centrage que FlatTransform
        active = (r >= lo) & (r < lo + side) & (c >= lo) & (c < lo + side)
    else:
        g = n_side // 2
        q = (r // g) * 2 + (c // g)                                # quadrant de chaque patch (ordre ligne)
        active = q >= n_levels - 1 - level
    patches = torch.nonzero(active).flatten() + 1
    return torch.cat([torch.zeros(1, dtype=torch.long), patches]).to(device)


def vit_forward_tokens(vit, x, keep=None):
    """forward_features d'un ViT timm, en ne gardant que les tokens `keep` après le pos_embed.
    keep=None : identique à vit.forward_features(x)."""
    x = vit.patch_embed(x)
    x = vit._pos_embed(x)
    if keep is not None:
        x = x.index_select(1, keep)
    x = getattr(vit, "patch_drop", nn.Identity())(x)
    x = getattr(vit, "norm_pre", nn.Identity())(x)
    x = vit.blocks(x)
    return vit.norm(x)


@torch.no_grad()
def copy_student_to_vit(student, vit):
    """Copie exacte des poids du flux image d'un StudentWithYPredictor dans un ViT timm
    (attn_x -> attn, mlp_x -> mlp, norm1_x -> norm1, norm2_x -> norm2, + patch_embed, cls_token,
    pos_embed, norm). Si vit.norm est nn.Identity (layernorm=False), la norme finale n'est pas copiée."""
    pairs = [(student.patch_embed, vit.patch_embed), (student.norm, vit.norm)]
    for blk_s, blk_t in zip(student.blocks, vit.blocks):
        pairs += [(blk_s.attn_x, blk_t.attn), (blk_s.mlp_x, blk_t.mlp),
                  (blk_s.norm1_x, blk_t.norm1), (blk_s.norm2_x, blk_t.norm2)]
    for m_s, m_t in pairs:
        for p_s, p_t in zip(m_s.parameters(), m_t.parameters()):
            p_t.copy_(p_s)
    vit.cls_token.copy_(student.cls_token)
    vit.pos_embed.copy_(student.pos_embed)


@torch.no_grad()
def update_ema_student_teacher(student, teacher, momentum=0.999):

    # --- patch embedding ---
    for p_s, p_t in zip(student.patch_embed.parameters(),
                        teacher.patch_embed.parameters()):
        p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)

    # --- cls token ---
    teacher.cls_token.data.mul_(momentum).add_(
        student.cls_token.data, alpha=1.0 - momentum
    )

    # --- pos embed ---
    teacher.pos_embed.data.mul_(momentum).add_(
        student.pos_embed.data, alpha=1.0 - momentum
    )

    # --- transformer blocks ---
    for blk_s, blk_t in zip(student.blocks, teacher.blocks):

        # attention
        for p_s, p_t in zip(blk_s.attn_x.parameters(),
                            blk_t.attn.parameters()):
            p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)

        # norm1
        for p_s, p_t in zip(blk_s.norm1_x.parameters(),
                            blk_t.norm1.parameters()):
            p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)

        # norm2
        for p_s, p_t in zip(blk_s.norm2_x.parameters(),
                            blk_t.norm2.parameters()):
            p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)

        # mlp
        for p_s, p_t in zip(blk_s.mlp_x.parameters(),
                            blk_t.mlp.parameters()):
            p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)

    # --- final norm ---
    for p_s, p_t in zip(student.norm.parameters(),
                        teacher.norm.parameters()):
        p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)