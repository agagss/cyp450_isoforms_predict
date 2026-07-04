
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Batch, Data
from torch_geometric.nn import (
    global_mean_pool,
)
from torch_geometric.nn import TransformerConv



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

# BaselineModel: GNN + MLP head only, no 3D or ESM-2 branches
@dataclass
class BaselineConfig:
    atom_in_dim: int = 11           # node feature dim from smiles_to_graph()
    bond_in_dim: int = 5           # edge feature dim
    gnn_hidden: int = 256
    gnn_layers: int = 8
    gnn_heads: int = 8
    mol_embed_dim: int = 256       # final molecule embedding size

    # 3D / Uni-Mol style conformer branch
    use_3d: bool = False
    conformer_dim: int = 64        # raw 3D distance/angle features per atom pair
    conformer_hidden: int = 256

    # Protein encoder
    esm_model_name: str = "facebook/esm2_t6_8M_UR50D"   # small ESM-2; swap for t33_650M etc.
    esm_layer: int = 6            # which transformer layer to pull from
    prot_embed_dim: int = 256      # projected protein embedding size
    freeze_esm: bool = True        # freeze ESM-2 backbone by default

    # Fusion
    fusion_dim: int = 256
    fusion_heads: int = 8
    fusion_dropout: float = 0.1

    # Classifier head
    head_hidden: int = 256
    head_dropout: float = 0.2
    head_layers = 3


class BaselineModel(nn.Module):
    def __init__(self, cfg: BaselineConfig = BaselineConfig()):
        super().__init__()
        self.cfg = cfg
        self.gnn_hidden = cfg.gnn_hidden
        self.node_proj = nn.Linear(cfg.atom_in_dim, cfg.gnn_hidden)
        self.edge_proj = nn.Linear(cfg.bond_in_dim, cfg.gnn_hidden)

        self.gnn = nn.ModuleList([
            GNNBlock(cfg.gnn_hidden, cfg.gnn_hidden, cfg.gnn_heads, cfg.gnn_hidden)
            for _ in range(cfg.gnn_layers)
        ])
        self._init_weights()

        mlp_layers = []
        in_dim = cfg.gnn_hidden
        hidden_dim = cfg.head_hidden
        for i in range(cfg.head_layers):
            mlp_layers.append(nn.Linear(in_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(cfg.head_dropout))
            in_dim = hidden_dim
        mlp_layers.append(nn.Linear(in_dim, 5))  # output layer

        self.mlp = nn.Sequential(*mlp_layers)

    def _init_weights(self):
        """Xavier init for all linear layers (except ESM-2)."""
        for name, m in self.named_modules():
            if "esm" in name:
                continue
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, batch: Batch) -> Tuple[Tensor, Tensor]:
        x = self.node_proj(batch.x)
        e = self.edge_proj(batch.edge_attr)

        for block in self.gnn:
            x = block(x, batch.edge_index, e)

        x = global_mean_pool(x, batch.batch)  # (B, gnn_hidden)
        logits = self.mlp(x)                  # (B, 1)
        probs  = torch.sigmoid(logits)
        return logits, probs
    

