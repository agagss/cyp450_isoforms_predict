"""
ESM-2 (protein) + Uni-Mol (molecule) + MLP

Architecture:
  - MoleculeEncoder  : PyG GNN + Uni-Mol-style 3D transformer → molecule embedding
  - ProteinEncoder   : ESM-2 pretrained LM → per-isoform protein embedding
  - FusionModule     : Cross-attention + concat fusion of mol + protein embeddings
  - CYP450Head       : Multi-task MLP classifier (one output per isoform)
  - CYP450Model      : Top-level wrapper that wires everything together

Isoforms covered (default): CYP1A2, CYP2C9, CYP2C19, CYP2D6, CYP3A4
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pyexpat import model
from typing import Dict, List, Optional, Tuple
from rdkit import Chem
from rdkit.Chem import AllChem
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Batch, Data
from torch_geometric.nn import (
    GATv2Conv,
    TransformerConv,
    global_add_pool,
    global_mean_pool,
    global_max_pool,
)
from transformers import AutoModel, AutoTokenizer
from .data import *



@dataclass
class CYP450Config:
    # Molecule encoder
    atom_in_dim: int = 11           # node feature dim from smiles_to_graph()
    bond_in_dim: int = 5           # edge feature dim
    gnn_hidden: int = 1024
    gnn_layers: int = 8
    gnn_heads: int = 8
    mol_embed_dim: int = 256      # final molecule embedding size

    # 3D / Uni-Mol style conformer branch
    use_3d: bool = False
    conformer_dim: int = 64        # raw 3D distance/angle features per atom pair
    conformer_hidden: int = 1024

    # Protein encoder
    esm_model_name: str = "facebook/esm2_t30_150M_UR50D"   # small ESM-2; swap for t33_650M etc.
    esm_layer: int = 6             # which transformer layer to pull from
    prot_embed_dim: int = 256     # projected protein embedding size
    freeze_esm: bool = True        # freeze ESM-2 backbone by default

    # Fusion
    fusion_dim: int = prot_embed_dim
    fusion_heads: int = 16
    fusion_dropout: float = 0.1
    fusion_num_heads = 8

    # Classifier head
    head_hidden: int = 1024
    head_dropout: float = 0.2
    head_layers = 4

    isoform: str = ''
    isoforms = ISOFORMS

    # Boosting ensemble
    use_boosting: bool = False     # replace MoleculeEncoder with BoostingMoleculeEncoder
    boosting_n_heads = 5



# ---------------------------------------------------------------------------
# 1. Molecule Encoder  (GNN 2D  +  optional 3D conformer branch)
# ---------------------------------------------------------------------------
class GNNBlock(nn.Module):
    """One TransformerConv layer with residual + layer norm."""

    def __init__(self, in_dim: int, out_dim: int, heads: int, edge_dim: int):
        super().__init__()
        self.conv = TransformerConv(
            in_channels=in_dim,
            out_channels=out_dim // heads,
            heads=heads,
            edge_dim=edge_dim,
            dropout=0.1,
            concat=True,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        out = self.conv(x, edge_index, edge_attr)
        return self.norm(out + self.proj(x))


class Conformer3DEncoder(nn.Module):
    """
    Encodes 3D atomic coordinates into a graph-level embedding via
    pairwise distance + angle features → attention pooling.

    Input:  pos  (N, 3)  — atom coordinates from RDKit AllChem.EmbedMolecule
            batch (N,)   — batch assignment vector
    Output: (B, conformer_hidden)
    """

    def __init__(self, cfg: CYP450Config):
        super().__init__()
        # raw features: inter-atomic distance (1) + sin/cos of angles (2) = 3
        self.mlp = nn.Sequential(
            nn.Linear(3, cfg.conformer_dim),
            nn.SiLU(),
            nn.Linear(cfg.conformer_dim, cfg.conformer_hidden),
            nn.SiLU(),
        )
        self.gate = nn.Linear(cfg.conformer_hidden, 1)

    def _pairwise_features(self, pos: Tensor, batch: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute per-atom summary features from 3D coordinates."""
        # Center each molecule
        batch_size = batch.max().item() + 1
        feats, masks = [], []
        for b in range(batch_size):
            idx = (batch == b).nonzero(as_tuple=True)[0]
            p = pos[idx]  # (n_atoms, 3)
            # centroid-relative distances
            centroid = p.mean(0, keepdim=True)
            rel = p - centroid                     # (n, 3)
            dist = rel.norm(dim=-1, keepdim=True)  # (n, 1)
            # per-atom features: [dist, x_norm, y_norm]  → 3-dim
            feat = torch.cat([dist, rel[:, :2] / (dist + 1e-8)], dim=-1)
            feats.append(self.mlp(feat))           # (n, conformer_hidden)
            masks.append(idx)
        return feats, masks

    def forward(self, pos: Tensor, batch: Tensor) -> Tensor:
        batch_size = int(batch.max().item()) + 1
        feats, _ = self._pairwise_features(pos, batch)
        out = []
        for feat in feats:
            # attention pooling
            w = torch.softmax(self.gate(feat), dim=0)  # (n, 1)
            out.append((w * feat).sum(0))              # (conformer_hidden,)
        return torch.stack(out, dim=0)                 # (B, conformer_hidden)


class MoleculeEncoder(nn.Module):
    """
    2D GNN (TransformerConv) + optional 3D conformer branch.
    Outputs a fixed-size molecule embedding for each graph in the batch.
    """

    def __init__(self, cfg: CYP450Config):
        super().__init__()
        self.cfg = cfg

        # Node / edge input projections
        self.node_proj = nn.Linear(cfg.atom_in_dim, cfg.gnn_hidden)
        self.edge_proj = nn.Linear(cfg.bond_in_dim, cfg.gnn_hidden)

        # Stack of GNN blocks
        self.gnn_blocks = nn.ModuleList([
            GNNBlock(cfg.gnn_hidden, cfg.gnn_hidden, cfg.gnn_heads, cfg.gnn_hidden)
            for _ in range(cfg.gnn_layers)
        ])

        # Readout: concat mean + sum pooling → linear
        self.readout = nn.Sequential(
            nn.Linear(cfg.gnn_hidden * 2, cfg.mol_embed_dim),
            nn.SiLU(),
            nn.LayerNorm(cfg.mol_embed_dim),
        )

        # Optional 3D branch
        if cfg.use_3d:
            self.conformer_enc = Conformer3DEncoder(cfg)
            self.merge_3d = nn.Sequential(
                nn.Linear(cfg.mol_embed_dim + cfg.conformer_hidden, cfg.mol_embed_dim),
                nn.SiLU(),
                nn.LayerNorm(cfg.mol_embed_dim),
            )

    def forward(self, batch: Batch) -> Tensor:
        """
        Args:
            batch: PyG Batch with .x, .edge_index, .edge_attr,
                   and optionally .pos (atom 3D coords)
        Returns:
            mol_embed: (B, mol_embed_dim)
        """
        x = self.node_proj(batch.x)
        e = self.edge_proj(batch.edge_attr)

        for block in self.gnn_blocks:
            x = block(x, batch.edge_index, e)

        # Dual pooling readout
        x_mean = global_mean_pool(x, batch.batch)   # (B, gnn_hidden)
        x_sum  = global_add_pool(x, batch.batch)    # (B, gnn_hidden)
        mol_embed = self.readout(torch.cat([x_mean, x_sum], dim=-1))  # (B, mol_embed_dim)

        # Fuse 3D conformer branch if available
        if self.cfg.use_3d and hasattr(batch, "pos") and batch.pos is not None:
            conf_embed = self.conformer_enc(batch.pos, batch.batch)  # (B, conformer_hidden)
            mol_embed = self.merge_3d(torch.cat([mol_embed, conf_embed], dim=-1))

        return mol_embed




# ---------------------------------------------------------------------------
# 2. Protein Encoder  (ESM-2 pretrained language model)
# ---------------------------------------------------------------------------
'''
class ProteinEncoder(nn.Module):
    """
    encode protien seq

    Usage pattern:
      - Cache embeddings at startup (proteins don't change per batch)
      - Return a tensor of shape (1, prot_embed_dim)
    """

    def __init__(self, cfg: CYP450Config):
        super().__init__()
        self.cfg = cfg

        # Lazy import so the file is importable without transformers installed
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.esm_model_name)
            self.esm = AutoModel.from_pretrained(
                cfg.esm_model_name,
                output_hidden_states=True,
            )
        except ImportError:
            raise ImportError("pip install transformers to use ProteinEncoder")

        if cfg.freeze_esm:
            for p in self.esm.parameters():
                p.requires_grad = False

        # ESM hidden size varies by model variant
        esm_hidden = self.esm.config.hidden_size
        self.proj = nn.Sequential(
            nn.Linear(esm_hidden, cfg.prot_embed_dim),
            nn.SiLU(),
            nn.LayerNorm(cfg.prot_embed_dim),
        )

        # Cache protein embeddings (computed once, reused every forward pass)
        self._cache: Optional[Tensor] = None

    @torch.no_grad()
    def _encode_sequences(self, sequences: List[str], device: torch.device) -> Tensor:
        """Tokenize + ESM encode a list of protein sequences → (N, esm_hidden)."""
        inputs = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(device)

        outputs = self.esm(**inputs, output_hidden_states=True)
        # Pull from the specified layer; mean-pool over sequence length
        hidden = outputs.hidden_states[self.cfg.esm_layer]  # (N, L, H)
        # Mask padding tokens for clean mean pooling
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        prot_embed = (hidden * mask).sum(1) / mask.sum(1)   # (N, H)
        #print('prot embed', prot_embed.shape)
        return prot_embed

    def get_protein_embeddings(self, device: torch.device) -> Tensor:
        if self._cache is None or self._cache.device != device:
            seqs = [CYP_SEQUENCES[iso] for iso in self.cfg.isoforms]
            raw = self._encode_sequences(seqs, device)       # (N, esm_hidden)
            self._cache = self.proj(raw).detach()            # (N, prot_embed_dim)
        return self._cache                                   # (N, prot_embed_dim)

    def forward(self, device: torch.device) -> Tensor:
        return self.get_protein_embeddings(device)
'''
class ProteinEncoder(nn.Module):
    def __init__(self, cfg: CYP450Config):
        super().__init__()
        self.cfg = cfg

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.esm_model_name)
            self.esm = AutoModel.from_pretrained(
                cfg.esm_model_name,
                output_hidden_states=True,
            )
        except ImportError:
            raise ImportError("pip install transformers to use ProteinEncoder")

        if cfg.freeze_esm:
            for p in self.esm.parameters():
                p.requires_grad = False

        esm_hidden = self.esm.config.hidden_size

        self.n_isoforms = len(cfg.isoforms)
        self.id_embed_dim = 32
        self.isoform_id_embed = nn.Embedding(self.n_isoforms, self.id_embed_dim)

        self.proj = nn.Sequential(
            nn.Linear(esm_hidden + self.id_embed_dim, cfg.prot_embed_dim),
            nn.SiLU(),
            nn.LayerNorm(cfg.prot_embed_dim),
        )

        self._esm_cache: Optional[Tensor] = None

    @torch.no_grad()
    def _encode_sequences(self, sequences: List[str], device: torch.device) -> Tensor:
        inputs = self.tokenizer(
            sequences, return_tensors="pt", padding=True, truncation=True, max_length=1024,
        ).to(device)
        outputs = self.esm(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[self.cfg.esm_layer]
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        prot_embed = (hidden * mask).sum(1) / mask.sum(1)
        return prot_embed

    def get_protein_embeddings(self, device: torch.device) -> Tensor:
        if self._esm_cache is None or self._esm_cache.device != device:
            seqs = [CYP_SEQUENCES[iso] for iso in self.cfg.isoforms]
            self._esm_cache = self._encode_sequences(seqs, device).detach()

        ids = torch.arange(self.n_isoforms, device=device)
        id_embeds = self.isoform_id_embed(ids)
        combined = torch.cat([self._esm_cache, id_embeds], dim=-1)
        return self.proj(combined)

    def forward(self, device: torch.device) -> Tensor:  
        return self.get_protein_embeddings(device)
    
# ---------------------------------------------------------------------------
# 3. Fusion Module  (Cross-attention: molecule queries protein keys/values)
# ---------------------------------------------------------------------------
class CrossAttentionFusion(nn.Module):
    """
    Fuses molecule embedding with protein embedding via cross-attention.

    molecule embedding  →  Query   (B, 1, fusion_dim)
    protein embedding   →  Key/Value (B, 1, fusion_dim)

    Output: (B, fusion_dim)
    """

    def __init__(self, cfg: CYP450Config):
        super().__init__()
        self.mol_proj  = nn.Linear(cfg.mol_embed_dim,  cfg.fusion_dim)
        self.prot_proj = nn.Linear(cfg.prot_embed_dim, cfg.fusion_dim)

        self.attn = nn.MultiheadAttention(
            embed_dim=cfg.fusion_dim,
            num_heads=cfg.fusion_num_heads,
            dropout=cfg.fusion_dropout,
            batch_first=True,
        )
        self.norm_q   = nn.LayerNorm(cfg.fusion_dim)
        self.norm_kv  = nn.LayerNorm(cfg.fusion_dim)
        self.norm_out = nn.LayerNorm(cfg.fusion_dim)

        self.ffn = nn.Sequential(
            nn.Linear(cfg.fusion_dim, cfg.fusion_dim * 2),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
            nn.Linear(cfg.fusion_dim * 2, cfg.fusion_dim),
        )

    def forward(self, mol_embed: Tensor, prot_embed: Tensor) -> Tensor:
        """
        Args:
            mol_embed:  (B, mol_embed_dim)
            prot_embed: (N_isoforms, prot_embed_dim) or (prot_embed_dim,)
        Returns:
            (B, fusion_dim)
        """
        B = mol_embed.size(0)

        q = self.norm_q(self.mol_proj(mol_embed))           # (B, fusion_dim)
        q = q.unsqueeze(1)                                   # (B, 1, fusion_dim)

        # Handle both single vector and multi-isoform matrix
        if prot_embed.dim() == 1:
            prot_embed = prot_embed.unsqueeze(0)             # (1, prot_embed_dim)
        
        kv = self.norm_kv(self.prot_proj(prot_embed))       # (N, fusion_dim)
        kv = kv.unsqueeze(0).expand(B, -1, -1)              # (B, N, fusion_dim)

        attn_out, _ = self.attn(q, kv, kv)                  # (B, 1, fusion_dim)

        # Residual against mean of KV rather than full KV (shape-safe)
        kv_mean = kv.mean(1, keepdim=True)                  # (B, 1, fusion_dim)
        out = self.norm_out(kv_mean + attn_out)              # (B, 1, fusion_dim)
        out = out + self.ffn(out)                            # (B, 1, fusion_dim)
        return out.squeeze(1)                                # (B, fusion_dim)



class FusionModule(nn.Module):
    """
    Full fusion: multi-head cross-attention + concat mol embedding + projection.

    Processes all N isoforms in parallel, returning one fused vector per isoform.
    Output shape: (B, N_isoforms, fusion_dim)
    """

    def __init__(self, cfg: CYP450Config):
        super().__init__()

        # ── Multi-head cross-attention ────────────────────────────────
        self.q_proj   = nn.Linear(cfg.prot_embed_dim, cfg.fusion_dim)
        self.k_proj   = nn.Linear(cfg.mol_embed_dim,  cfg.fusion_dim)
        self.v_proj   = nn.Linear(cfg.mol_embed_dim,  cfg.fusion_dim)
        self.out_proj = nn.Linear(cfg.fusion_dim,      cfg.fusion_dim)

        assert cfg.fusion_dim % cfg.fusion_num_heads == 0, \
            f"fusion_dim {cfg.fusion_dim} must be divisible by num_heads {cfg.fusion_num_heads}"

        self.fusion_num_heads = cfg.fusion_num_heads
        self.head_dim  = cfg.fusion_dim // cfg.fusion_num_heads
        self.scale     = self.head_dim ** -0.5

        self.attn_drop = nn.Dropout(cfg.fusion_dropout)
        self.norm      = nn.LayerNorm(cfg.fusion_dim)

        # ── Final projection (applied per isoform) ────────────────────
        self.final_proj = nn.Sequential(
            nn.Linear(cfg.fusion_dim + cfg.mol_embed_dim, cfg.fusion_dim),
            nn.SiLU(),
            nn.LayerNorm(cfg.fusion_dim),
            nn.Dropout(cfg.fusion_dropout),
        )

    def _multihead_cross_attn(
        self,
        query: Tensor,   # (B, N, prot_embed_dim) ← N isoform embeddings per molecule
        key:   Tensor,   # (B, 1, mol_embed_dim)  ← molecule embedding
        value: Tensor,   # (B, 1, mol_embed_dim)  ← molecule embedding
    ) -> Tensor:         # (B, N, fusion_dim)

        B, N, _ = query.shape
        H, D = self.fusion_num_heads, self.head_dim

        # Project queries: (B, N, prot_embed_dim) → (B*N, H, 1, D)
        q = self.q_proj(query).view(B * N, H, 1, D)

        # Project key/value: (B, 1, mol_embed_dim) → (B, H, 1, D)
        # then expand over N isoforms → (B*N, H, 1, D)
        k = self.k_proj(key.squeeze(1)).view(B, H, 1, D).unsqueeze(1).expand(B, N, H, 1, D).reshape(B * N, H, 1, D)
        v = self.v_proj(value.squeeze(1)).view(B, H, 1, D).unsqueeze(1).expand(B, N, H, 1, D).reshape(B * N, H, 1, D)

        # Scaled dot-product → (B*N, H, 1, D)
        attn = (q @ k.transpose(-2, -1)) * self.scale   # (B*N, H, 1, 1)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out  = (attn @ v).view(B * N, H * D)            # (B*N, fusion_dim)

        out = self.norm(self.out_proj(out))              # (B*N, fusion_dim)
        return out.view(B, N, H * D)                    # (B, N, fusion_dim)

    def forward(self, mol_embed: Tensor, prot_embed: Tensor) -> Tensor:
        """
        Args:
            mol_embed:  (B, mol_embed_dim)
            prot_embed: (N, prot_embed_dim)  — one row per isoform
        Returns:
            fused:      (B, N, fusion_dim)
        """
        B = mol_embed.size(0)
        N = prot_embed.size(0)

        # key/value from molecule: (B, 1, mol_embed_dim)
        kv_src = mol_embed.unsqueeze(1)                      # (B, 1, mol_embed_dim)

        cross = self._multihead_cross_attn(
            query=prot_embed.unsqueeze(0).expand(B, -1, -1),  # (B, N, prot_embed_dim)
            key=kv_src,                                        # (B, 1, mol_embed_dim)
            value=kv_src,                                      # (B, 1, mol_embed_dim)
        )                                                      # (B, N, fusion_dim)

        # Concat cross-attended prot with mol_embed (broadcast mol over N)
        mol_exp = mol_embed.unsqueeze(1).expand(B, N, -1)     # (B, N, mol_embed_dim)
        fused = self.final_proj(torch.cat([cross, mol_exp], dim=-1))
        return fused                                           # (B, N, fusion_dim)


'''
class FusionModule(nn.Module):
    """
    Full fusion: cross-attention + concat mol embedding + projection.
    """

    def __init__(self, cfg: CYP450Config):
        super().__init__()
        self.cross_attn = CrossAttentionFusion(cfg)

        self.final_proj = nn.Sequential(
            nn.Linear(cfg.fusion_dim + cfg.mol_embed_dim, cfg.fusion_dim),
            nn.SiLU(),
            nn.LayerNorm(cfg.fusion_dim),
            nn.Dropout(cfg.fusion_dropout),
        )

    def forward(self, mol_embed: Tensor, prot_embed: Tensor) -> Tensor:
        """
        Returns:
            fused: (B, fusion_dim)
        """
        cross = self.cross_attn(mol_embed, prot_embed)           # (B, fusion_dim)
        fused = self.final_proj(torch.cat([cross, mol_embed], dim=-1))
        return fused                                              # (B, fusion_dim)
'''
# ---------------------------------------------------------------------------
# 4. CYP450 Multi-task Classifier Head
# ---------------------------------------------------------------------------
class IsoformAdapter(nn.Module):
    """
    Lightweight per-isoform residual adapter applied to the fused embedding
    before the shared trunk. 
    
    Each isoform gets its own small bottleneck
    (down-project -> nonlin -> up-project) added back as a residual, so the
    shared trunk still sees a representation in the same space, but each
    isoform can locally warp it. 

    Cheap in params (bottleneck_dim << fusion_dim),
    so it won't overfit low-data isoforms, but gives weak isoforms a private
    gradient pathway that doesn't have to fight the shared trunk's gradients
    from the dominant isoforms.
    """

    def __init__(self, fusion_dim: int, n_isoforms: int, bottleneck_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.n_isoforms = n_isoforms

        self.down = nn.ModuleList([
            nn.Linear(fusion_dim, bottleneck_dim) for _ in range(n_isoforms)
        ])
        self.up = nn.ModuleList([
            nn.Linear(bottleneck_dim, fusion_dim) for _ in range(n_isoforms)
        ])
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(fusion_dim)

        # Zero-init the up-projection so adapters start as a no-op (identity),
        # and only diverge from the shared representation as training signals
        # that an isoform needs it. Prevents the adapter from destabilizing
        # training early on.
        for up_proj in self.up:
            nn.init.zeros_(up_proj.weight)
            nn.init.zeros_(up_proj.bias)

    def forward(self, fused: Tensor) -> Tensor:
        """
        Args:
            fused: (B, N, fusion_dim)
        Returns:
            adapted: (B, N, fusion_dim)
        """
        B, N, D = fused.shape
        outs = []
        for i in range(N):
            slot = fused[:, i, :]                      # (B, fusion_dim)
            delta = self.up[i](self.drop(self.act(self.down[i](slot))))
            outs.append(slot + delta)                  # residual
        adapted = torch.stack(outs, dim=1)              # (B, N, fusion_dim)
        return self.norm(adapted)



class CYP450Head(nn.Module):

    def __init__(self, cfg: CYP450Config):
        super().__init__()
        self.n_isoforms = len(cfg.isoforms)

        self.adapter = IsoformAdapter(
            fusion_dim=cfg.fusion_dim,
            n_isoforms=self.n_isoforms,
            bottleneck_dim=max(16, cfg.fusion_dim // 16),
            dropout=cfg.head_dropout,
        )

        # Shared trunk applied per-isoform slot
        layers = []
        in_dim = cfg.fusion_dim
        hidden = cfg.head_hidden

        for i in range(cfg.head_layers):
            out_dim = hidden if i < cfg.head_layers - 1 else hidden // 2
            layers.append(nn.Linear(in_dim, out_dim))
            if i < cfg.head_layers - 1:
                layers.append(nn.SiLU())
                layers.append(nn.Dropout(cfg.head_dropout))
                layers.append(nn.LayerNorm(out_dim))
            in_dim = out_dim

        self.trunk = nn.Sequential(*layers)

        # One output head per isoform
        self.task_heads = nn.ModuleList([
            nn.Linear(cfg.head_hidden // 2, 1)
            for _ in range(self.n_isoforms)
        ])

    def forward(self, fused: Tensor) -> Tensor:
        """
        Args:
            fused:  (B, N, fusion_dim)
        Returns:
            logits: (B, N)
        """
        B, N, _ = fused.shape
        # Flatten batch and isoform dims, run shared trunk, restore
        trunk_out = self.trunk(fused.view(B * N, -1))       # (B*N, head_hidden//2)
        trunk_out = trunk_out.view(B, N, -1)                # (B, N, head_hidden//2)

        # Per-isoform linear heads → concat along isoform dim
        logits = torch.cat(
            [self.task_heads[i](trunk_out[:, i, :]) for i in range(N)],
            dim=-1,
        )                                                    # (B, N)
        return logits



class CYP450BoostHead(nn.Module):
    """
    Gradient boosting-style ensemble of weak MLP classifiers.

    Input:  (B, N, fusion_dim)
    Output: (B, N) — summed raw logits across all weak learners, one per isoform
    """

    def __init__(self, cfg: CYP450Config):
        super().__init__()
        self.n_heads = cfg.boosting_n_heads
        self.n_isoforms = len(cfg.isoforms)

        def _make_trunk(in_dim: int) -> nn.Sequential:
            layers = []
            in_d = in_dim
            for i in range(cfg.head_layers):
                out_d = cfg.head_hidden if i < cfg.head_layers - 1 else cfg.head_hidden // 2
                layers.append(nn.Linear(in_d, out_d))
                if i < cfg.head_layers - 1:
                    layers.append(nn.SiLU())
                    layers.append(nn.Dropout(cfg.head_dropout))
                    layers.append(nn.LayerNorm(out_d))
                in_d = out_d
            return nn.Sequential(*layers)

        # First head takes fusion_dim; subsequent heads take fusion_dim + N
        # (previous cumulative logits for all isoforms appended as residual signal)
        self.trunks = nn.ModuleList([
            _make_trunk(cfg.fusion_dim if i == 0 else cfg.fusion_dim + self.n_isoforms)
            for i in range(self.n_heads)
        ])

        # Each boosting head has one output linear per isoform
        self.output_heads = nn.ModuleList([
            nn.ModuleList([nn.Linear(cfg.head_hidden // 2, 1) for _ in range(self.n_isoforms)])
            for _ in range(self.n_heads)
        ])

        self.head_weights = nn.Parameter(torch.ones(self.n_heads) / self.n_heads)

    def _run_head(self, trunk: nn.Sequential, iso_heads: nn.ModuleList, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, N, in_dim)
        Returns:
            logits: (B, N)
        """
        B, N, _ = x.shape
        feat = trunk(x.view(B * N, -1)).view(B, N, -1)     # (B, N, head_hidden//2)
        return torch.cat(
            [iso_heads[i](feat[:, i, :]) for i in range(N)], dim=-1
        )                                                    # (B, N)

    def forward(self, fused: Tensor) -> Tensor:
        """
        Args:
            fused: (B, N, fusion_dim)
        Returns:
            logits: (B, N)
        """
        B, N, _ = fused.shape
        weights = torch.softmax(self.head_weights, dim=0)    # (n_heads,)
        cumulative_logits = None

        for i, (trunk, iso_heads) in enumerate(zip(self.trunks, self.output_heads)):
            if i == 0:
                x = fused                                    # (B, N, fusion_dim)
            else:
                # Append previous logits per isoform as residual signal
                prev = cumulative_logits.detach()            # (B, N)
                prev_exp = prev.unsqueeze(-1).expand(B, N, 1)
                # broadcast prev across the isoform dim of fused
                x = torch.cat(
                    [fused, prev.unsqueeze(1).expand(B, N, N)], dim=-1
                )                                            # (B, N, fusion_dim + N)

            head_out = self._run_head(trunk, iso_heads, x)  # (B, N)

            if cumulative_logits is None:
                cumulative_logits = weights[i] * head_out
            else:
                cumulative_logits = cumulative_logits + weights[i] * head_out

        return cumulative_logits                             # (B, N)# ---------------------------------------------------------------------------
# 5. Top-level CYP450Model
# ---------------------------------------------------------------------------
class CYP450Model(nn.Module):
    """
    Full CYP450 multi-task prediction model.

    Forward pass:
        mol_batch  : PyG Batch of molecules (from smiles_to_graph())
    Returns:
        logits     : (B, N)  — raw logits, one per isoform
        probs      : (B, N)  — sigmoid probabilities

    Molecule encoder is selected by cfg.use_boosting:
        False (default) : MoleculeEncoder        — single GNN, mean+sum dual pooling
        True            : BoostingMoleculeEncoder
    """

    def __init__(self, cfg: CYP450Config = CYP450Config()):
        super().__init__()
        self.cfg = cfg

        self.mol_encoder = MoleculeEncoder(cfg)
        self.prot_encoder = ProteinEncoder(cfg)
        self.fusion       = FusionModule(cfg)
        if not cfg.use_boosting:
            self.head = CYP450Head(cfg)
        else:
            self.head = CYP450BoostHead(cfg)
        self._init_weights()

    def _init_weights(self):
        """Xavier init for all linear layers (except ESM-2)."""
        for name, m in self.named_modules():
            if "esm" in name:
                continue
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, mol_batch: Batch) -> Tuple[Tensor, Tensor]:
        device = mol_batch.x.device

        mol_embed  = self.mol_encoder(mol_batch)                    # (B, mol_embed_dim)
        prot_embed = self.prot_encoder(device)                      # (N, prot_embed_dim)
        fused      = self.fusion(mol_embed, prot_embed)             # (B, N, fusion_dim)
        logits     = self.head(fused)                               # (B, N)
        probs      = torch.sigmoid(logits)                          # (B, N)

        return logits, probs

























