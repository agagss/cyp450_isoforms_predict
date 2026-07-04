"""
https://github.com/zonwoo/GTransCYPs/
"""

import os
import argparse
import time
import numpy as np
import pandas as pd
import random
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix
import pandas as pd
from deepchem.feat import PagtnMolGraphFeaturizer

from tqdm import tqdm
from rdkit import Chem
from deepchem.feat import PagtnMolGraphFeaturizer

import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
import torch.nn.functional as F 
from torch.nn import Linear, BatchNorm1d, ModuleList
from torch_geometric.nn import TransformerConv, global_add_pool, GlobalAttention
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from torch_geometric.nn import TransformerConv, TopKPooling
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool
from torch_geometric.nn import SAGEConv, global_mean_pool, global_max_pool

from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')


random.seed(645)
np.random.seed(645)                            # numpy — RDKit featurization uses it
torch.manual_seed(645)
torch.cuda.manual_seed_all(645)               # covers multi-GPU, harmless on single/CPU
torch.backends.cudnn.deterministic = True    # cuDNN picks same algorithm every run
torch.backends.cudnn.benchmark = False       # disables auto-tuner which is non-deterministic


class GTransCYPs(torch.nn.Module):
    def __init__(self, feature_size, model_params):
        super(GTransCYPs, self).__init__()
        embedding_size = model_params["model_embedding_size"]
        n_heads = model_params["model_attention_heads"]
        self.n_layers = model_params["model_layers"]
        dropout_rate = model_params["model_dropout_rate"]
        dense_neurons = model_params["model_dense_neurons"]
        edge_dim = model_params["model_edge_dim"]
        self.conv_layers = ModuleList()
        self.transf_layers = ModuleList()
        self.bn_layers = ModuleList()
        self.conv1 = TransformerConv(feature_size, 
                                    embedding_size, 
                                    heads=n_heads, 
                                    dropout=dropout_rate,
                                    edge_dim=edge_dim,
                                    beta=True) 
        self.transf1 = Linear(embedding_size*n_heads, embedding_size)
        self.bn1 = BatchNorm1d(embedding_size)

        for _ in range(self.n_layers):
            self.conv_layers.append(TransformerConv(embedding_size, 
                                                    embedding_size, 
                                                    heads=n_heads, 
                                                    dropout=dropout_rate,
                                                    edge_dim=edge_dim,
                                                    beta=True))
            self.transf_layers.append(Linear(embedding_size*n_heads, embedding_size))
            self.bn_layers.append(BatchNorm1d(embedding_size))
        self.attention_pool = GlobalAttention(gate_nn=Linear(embedding_size, 1))
        self.linears = ModuleList([Linear(embedding_size, dense_neurons),
                                   Linear(dense_neurons, int(dense_neurons/2)),
                                   Linear(int(dense_neurons/2), 1)])
    def forward(self, x, edge_attr, edge_index, batch_index):
        x = self.conv1(x, edge_index, edge_attr)
        x = torch.relu(self.transf1(x))
        x = self.bn1(x)
        local_representation = []
        for i in range(self.n_layers):
            x = self.conv_layers[i](x, edge_index, edge_attr)
            x = torch.relu(self.transf_layers[i](x))
            x = self.bn_layers[i](x)
            local_representation.append(x) 
        x = sum(local_representation)
        x = self.attention_pool(x, batch_index)

        for linear in self.linears[:-1]:
            x = torch.relu(linear(x))
            x = F.dropout(x, p=0.8, training=self.training)
        x = self.linears[-1](x)

        return x

class GIN(torch.nn.Module):
    def __init__(self, feature_size, model_params):
        super(GIN, self).__init__()
        embedding_size = model_params["model_embedding_size"]
        n_heads = model_params["model_attention_heads"]
        self.n_layers = model_params["model_layers"]
        dropout_rate = model_params["model_dropout_rate"]
        dense_neurons = model_params["model_dense_neurons"]
        edge_dim = model_params["model_edge_dim"]
        self.conv_layers = ModuleList([GINConv(Linear(feature_size, embedding_size))])

        for _ in range(self.n_layers - 1):
            self.conv_layers.append(GINConv(Linear(embedding_size, embedding_size)))
        self.linear1 = Linear(embedding_size * 2, dense_neurons)
        self.linear2 = Linear(dense_neurons, int(dense_neurons / 2))
        self.linear3 = Linear(int(dense_neurons / 2), 1)

    def forward(self, x, edge_attr, edge_index, batch_index):
        for i in range(self.n_layers):
            x = self.conv_layers[i](x, edge_index)
            x = F.relu(x)
        x = torch.cat([global_max_pool(x, batch_index), global_mean_pool(x, batch_index)], dim=1)
        x = torch.relu(self.linear1(x))
        x = F.dropout(x, p=0.8, training=self.training)
        x = torch.relu(self.linear2(x))
        x = F.dropout(x, p=0.8, training=self.training)
        x = self.linear3(x)

        return x
    
class GraphSAGE(torch.nn.Module):
    def __init__(self, feature_size, model_params):
        super(GraphSAGE, self).__init__()
        embedding_size = model_params["model_embedding_size"]
        dense_neurons = model_params["model_dense_neurons"]
        self.n_layers = model_params["model_layers"]
        dropout_rate = model_params["model_dropout_rate"]
        self.conv_layers = ModuleList([SAGEConv(feature_size, embedding_size)] +
                                      [SAGEConv(embedding_size, embedding_size) for _ in range(self.n_layers - 1)])
        self.bn_layers = ModuleList([BatchNorm1d(embedding_size) for _ in range(self.n_layers)])
        self.linear1 = Linear(embedding_size * 2, dense_neurons)
        self.linear2 = Linear(dense_neurons, int(dense_neurons / 2))
        self.linear3 = Linear(int(dense_neurons / 2), 1)

    def forward(self, x, edge_attr, edge_index, batch_index): 
        for conv_layer, bn_layer in zip(self.conv_layers, self.bn_layers):
            x = F.relu(bn_layer(conv_layer(x, edge_index)))

        x = torch.cat([global_max_pool(x, batch_index), global_mean_pool(x, batch_index)], dim=1)
        x = torch.relu(self.linear1(x))
        x = F.dropout(x, p=0.8, training=self.training)
        x = torch.relu(self.linear2(x))
        x = F.dropout(x, p=0.8, training=self.training)
        x = self.linear3(x)

        return x




ISOFORMS = ["1a2", "2c19", "2c9", "2d6", "3a4"]


class MoleculeDataset(torch.utils.data.Dataset):
    def __init__(self, df, isoform="1a2", smiles_col="smiles", test=False):
        """
        df      = DataFrame with columns: smiles, label_1a2, label_2c19,
                  label_2c9, label_2d6, label_3a4 (sparse — many NaN)
        isoform = which isoform to train on, e.g. "1a2" -> uses column
                  'label_1a2'. Rows where that column is NaN are dropped;
                  other isoforms' NaNs don't matter here (single-task).
        """
        assert isoform in ISOFORMS, f"isoform must be one of {ISOFORMS}"
        self.test = test
        self.smiles_col = smiles_col
        self.label_col = f"label_{isoform}"

        df = df.dropna(subset=[smiles_col, self.label_col]).reset_index(drop=True)
        self.df = df

        self.data_list = self._process()
        print(f"[{self.label_col}] {len(self.data_list)} samples "
              f"(dropped {df.shape[0] - len(self.data_list)} unparsable SMILES)")

    def _process(self):
        featurizer = PagtnMolGraphFeaturizer(max_length=5)
        data_list = []

        for _, row in tqdm(self.df.iterrows(), total=self.df.shape[0]):
            mol = Chem.MolFromSmiles(row[self.smiles_col])
            if mol is None:
                continue  # skip unparsable SMILES

            f = featurizer._featurize(mol)
            data = Data(
                x=torch.tensor(f.node_features, dtype=torch.float),
                edge_index=torch.tensor(f.edge_index, dtype=torch.long),
                edge_attr=torch.tensor(f.edge_features, dtype=torch.float),
                y=self._get_label(row[self.label_col]),
            )
            data_list.append(data)

        return data_list

    def _get_label(self, label):
        return torch.tensor([int(label)], dtype=torch.int64)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    # PyG-style aliases (used by some loaders/utilities)
    def len(self):
        return len(self.data_list)

    def get(self, idx):
        return self.data_list[idx]


MODEL_PARAMS = {
    "model_embedding_size": 128,
    "model_attention_heads": 4,
    "model_layers": 3,
    "model_dropout_rate": 0.2,
    "model_dense_neurons": 256,
    "model_edge_dim": 42,          # PAGTN bond feature dim -- must match featurizer
}
FEATURE_SIZE = 94                  # PAGTN atom feature dim -- must match featurizer

MODEL_REGISTRY = {
    "gtrans": GTransCYPs,
    "gin": GIN,
    "sage": GraphSAGE,
}


def build_model(name: str) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}', choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](feature_size=FEATURE_SIZE, model_params=MODEL_PARAMS)


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------
def train_epoch(model, loader, optimizer, loss_fn, device) -> float:
    model.train()
    total_loss, n = 0.0, 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(batch.x, batch.edge_attr, batch.edge_index, batch.batch)  # (B, 1)
        labels = batch.y.view(-1, 1).float()                                     # (B, 1)

        loss = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        n += labels.size(0)

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    all_probs, all_labels = [], []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_attr, batch.edge_index, batch.batch)
        probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
        labels = batch.y.view(-1).cpu().numpy()

        all_probs.append(probs)
        all_labels.append(labels)

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    auc_roc = roc_auc_score(all_labels, all_probs)
    auc_pr = average_precision_score(all_labels, all_probs)

    precision, recall, thresholds = precision_recall_curve(all_labels, all_probs)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    preds = (all_probs >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(all_labels, preds).ravel()

    return {
        "auc_roc": round(float(auc_roc), 4),
        "auc_pr": round(float(auc_pr), 4),
        "best_f1": round(float(f1_scores[best_idx]), 4),
        "threshold": round(float(best_threshold), 4),
        "precision": round(float(precision[best_idx]), 4),
        "recall": round(float(recall[best_idx]), 4),
        "accuracy": round(float((tp + tn) / (tp + tn + fp + fn)), 4),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


# ---------------------------------------------------------------------------
# Train + evaluate a single (model, isoform) pair, returning the best metrics
# ---------------------------------------------------------------------------
def run_single(model_name, isoform, train_df, test_df, args, device):
    train_dataset = MoleculeDataset(df=train_df, isoform=isoform, smiles_col=args.smiles_col)
    test_dataset = MoleculeDataset(df=test_df, isoform=isoform, smiles_col=args.smiles_col)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = build_model(model_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    pos_weight_t = None
    if args.pos_weight is not None:
        pos_weight_t = torch.tensor([args.pos_weight], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight_t)

    best_auc = -1.0
    best_metrics = None
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        scheduler.step()
        end = time.time()
        print(f"[{model_name}/{isoform}] Epoch {epoch}/{args.epochs} - train_loss: {train_loss:.4f} - time: {end - start:.2f}s")

        if epoch % 5 == 0 or epoch == args.epochs:
            metrics = evaluate(model, test_loader, device)
            print(f"  eval: {metrics}")
            '''
            if metrics["auc_pr"] > best_auc:
                best_auc = metrics["auc_pr"]
                best_metrics = metrics
                torch.save(
                    model.state_dict(),
                    os.path.join(args.out_dir, f"{model_name}_{isoform}_best.pt"),
                )
            '''

    if best_metrics is None:
        best_metrics = evaluate(model, test_loader, device)

    return best_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        default="gtrans",
        help="Comma-separated list of models to train, e.g. 'gtrans,gin,sage'",
    )
    parser.add_argument("--csv_path", default="data/CYP450.csv", help="CSV with smiles/label/group columns")
    parser.add_argument("--smiles_col", default="smiles")
    parser.add_argument("--group_col", default="group", help="Column distinguishing train/test rows")
    parser.add_argument("--train_group", default="training set")
    parser.add_argument("--test_group", default="test set")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--pos_weight", type=float, default=None, help="Optional pos_weight for BCEWithLogitsLoss (imbalanced labels)")
    parser.add_argument("--out_dir", default="output")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in model_names:
        if m not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model '{m}', choose from {list(MODEL_REGISTRY)}")

    # --- data ---
    df = pd.read_csv(args.csv_path)
    train_df = df[df[args.group_col] == args.train_group]
    test_df = df[df[args.group_col] == args.test_group]

    # results[model_name][f"label_{isoform}"] -> metrics dict
    results = {}

    for model_name in model_names:
        print(f"\n=== Model: {model_name} ===")
        per_isoform = {}
        for isoform in ISOFORMS:
            print(f"\n--- {model_name} / label_{isoform} ---")
            metrics = run_single(model_name, isoform, train_df, test_df, args, device)
            per_isoform[f"label_{isoform}"] = metrics
        # DataFrame: index = metric names, columns = label_1a2 ... label_3a4
        results[model_name] = pd.DataFrame(per_isoform)

    # Wide-format table matching main.py's results.csv:
    #   top-level columns = model name, second-level columns = isoform label,
    #   rows = metric name
    combined = pd.concat(
        [results[m] for m in model_names],
        axis=1,
        keys=model_names,
    )
    out_path = os.path.join(args.out_dir, "zonwoo_bce_unweighted.csv")
    combined.to_csv(out_path, index=True)
    print(f"\nSaved results table to {out_path}")
    print(combined)


if __name__ == "__main__":
    main()