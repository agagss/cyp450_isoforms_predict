"""
inspect_structure.py
======================
Static model-structure inspector — NO forward pass, no input data required.
Walks every submodule of a PyTorch model and reports its *declared*
input/output shape based on constructor attributes (in_features,
out_channels, embedding dims, etc.). Useful for sanity-checking model
architecture/wiring before you have real data or a working dataloader.

Usage
-----
    from inspect_structure import print_model_structure

    model = CYP450Model()
    print_model_structure(model)

Or via CLI:
    python inspect_structure.py --model-file my_model_file.py

where my_model_file.py defines:
    def build():
        return model
"""

from __future__ import annotations

import torch.nn as nn
from typing import Optional, List
from utils.cyp450_model import *

# ---------------------------------------------------------------------------
# Per-layer-type shape description (static, attribute-based — no data needed)
# ---------------------------------------------------------------------------

def _describe_layer(module: nn.Module) -> str:
    """Return a string like 'in=256 -> out=512' based on known layer attrs."""
    cls = type(module).__name__

    # --- Linear ---
    if isinstance(module, nn.Linear):
        return f"in_features={module.in_features} -> out_features={module.out_features}"

    # --- Conv / Pooling ---
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return (f"in_channels={module.in_channels} -> out_channels={module.out_channels}, "
                f"kernel_size={module.kernel_size}, stride={module.stride}")

    if isinstance(module, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
                            nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d)):
        return f"kernel_size={module.kernel_size}, stride={module.stride}"

    # --- Normalization ---
    if isinstance(module, nn.LayerNorm):
        return f"normalized_shape={module.normalized_shape}"

    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        return f"num_features={module.num_features}"

    # --- Embedding ---
    if isinstance(module, nn.Embedding):
        return f"num_embeddings={module.num_embeddings} -> embedding_dim={module.embedding_dim}"

    # --- Dropout / activations (shape-preserving, no dims to report) ---
    if isinstance(module, (nn.Dropout, nn.ReLU, nn.SiLU, nn.GELU, nn.Sigmoid,
                            nn.Tanh, nn.LeakyReLU, nn.ELU, nn.Softmax)):
        return "(shape-preserving)"

    # --- Multihead attention ---
    if isinstance(module, nn.MultiheadAttention):
        return f"embed_dim={module.embed_dim}, num_heads={module.num_heads}"

    # --- PyG layers (duck-typed by common attr names; works without import) ---
    attrs = []
    for in_attr, out_attr in [
        ("in_channels", "out_channels"),
        ("in_dim", "out_dim"),
        ("input_dim", "output_dim"),
    ]:
        if hasattr(module, in_attr) and hasattr(module, out_attr):
            attrs.append(f"{in_attr}={getattr(module, in_attr)} -> {out_attr}={getattr(module, out_attr)}")
    if hasattr(module, "heads"):
        attrs.append(f"heads={getattr(module, 'heads')}")
    if hasattr(module, "edge_dim") and getattr(module, "edge_dim") is not None:
        attrs.append(f"edge_dim={getattr(module, 'edge_dim')}")
    if attrs:
        return ", ".join(attrs)

    # --- ModuleList / Sequential / custom containers: no direct shape ---
    if isinstance(module, (nn.ModuleList, nn.Sequential, nn.ModuleDict)):
        return f"(container, {len(list(module.children()))} children)"

    return ""  # unknown / no declared shape info available


# ---------------------------------------------------------------------------
# Tree printer
# ---------------------------------------------------------------------------

def print_model_structure(
    model: nn.Module,
    max_depth: Optional[int] = None,
    include: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None,
):
    """
    Print every submodule with indentation showing nesting depth, plus its
    declared in/out shape info where available. No forward pass is run.

    Parameters
    ----------
    model : nn.Module
    max_depth : Optional[int]
        Limit recursion depth (root model = depth 0). None = no limit.
    include / exclude : Optional[List[str]]
        Filter by substring match on the dotted module name.
    """
    print(f"Model: {type(model).__name__}")
    print("=" * 100)

    n_params_total = sum(p.numel() for p in model.parameters())
    n_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {n_params_total:,}  |  Trainable: {n_params_trainable:,}\n")

    header = f"{'Depth':<6}{'Module Path':<45}{'Class':<22}{'Shape info / params'}"
    print(header)
    print("-" * 100)

    for name, module in model.named_modules():
        if name == "":
            continue  # skip root, already printed above

        depth = name.count(".") + 1
        if max_depth is not None and depth > max_depth:
            continue
        if include and not any(s in name for s in include):
            continue
        if exclude and any(s in name for s in exclude):
            continue

        indent = "  " * (depth - 1)
        display_name = indent + name.split(".")[-1]
        cls = type(module).__name__
        shape_info = _describe_layer(module)

        n_params = sum(p.numel() for p in module.parameters(recurse=False))
        param_str = f"params={n_params:,}" if n_params > 0 else ""

        info = " | ".join(s for s in [shape_info, param_str] if s)

        print(f"{depth:<6}{display_name:<45}{cls:<22}{info}")

    print("-" * 100)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    model = CYP450Model(CYP450Config())
    print_model_structure(model, exclude=["esm"])