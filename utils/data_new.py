import requests
from typing import List
import numpy as np



ISOFORM_TO_UNIPROT = {
    "label_1a2":  "P05177",   # CYP1A2
    "label_2c19": "P33261",   # CYP2C19
    "label_2c9":  "P11712",   # CYP2C9
    "label_2d6":  "P10635",   # CYP2D6
    "label_3a4":  "P08684",   # CYP3A4
}

ISOFORMS: List[str] = list(ISOFORM_TO_UNIPROT.keys())
# change keys to match your dataset column names

N_ISOFORMS: int = len(ISOFORMS)

''' Fetch protein sequence from UniProt and cache results to avoid repeated API calls. '''
def fetch_uniprot_sequence(uniprot_id: str) -> str:

    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    r = requests.get(url)
    r.raise_for_status()
    # FASTA format: first line is header, rest is sequence
    lines = r.text.strip().split("\n")
    return "".join(lines[1:])


def load_cyp_sequences(ids: dict = ISOFORM_TO_UNIPROT, cache_path: str = "data/cyp_sequences.json") -> dict:

    import json, os

    # Load from cache if available
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            print(f"[UniProt] Loaded sequences from cache: {cache_path}")
            return json.load(f)

    sequences = {}
    for name, uid in ids.items():
        print(f"[UniProt] Fetching {name} ({uid})...")
        sequences[name] = fetch_uniprot_sequence(uid)

    with open(cache_path, "w") as f:
        json.dump(sequences, f, indent=2)
        print(f"[UniProt] Cached to {cache_path}")

    return sequences

CYP_SEQUENCES = load_cyp_sequences()

''' Dataset class for CYP450 data - assumes a DataFrame with columns: 'smiles', 'label_1a2', 'label_2c19', 'label_2c9', 'label_2d6', 'label_3a4' '''
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple
from rdkit import Chem
from rdkit.Chem import AllChem
import torch
from torch_geometric.data import Batch, Data
import pandas as pd


def smiles_to_graph(smiles: str, add_hydrogens: bool = False, use_3d: bool = False) -> Optional[Data]:
    """Convert SMILES → PyG Data with node + edge features."""

    data_dict = {}

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    if add_hydrogens:
        mol = Chem.AddHs(mol)

    HYBRIDIZATION = {
        Chem.rdchem.HybridizationType.S:     0,
        Chem.rdchem.HybridizationType.SP:    1,
        Chem.rdchem.HybridizationType.SP2:   2,
        Chem.rdchem.HybridizationType.SP3:   3,
        Chem.rdchem.HybridizationType.SP3D:  4,
        Chem.rdchem.HybridizationType.SP3D2: 5,
        Chem.rdchem.HybridizationType.OTHER: 6,
    }
    BOND_TYPE = {
        Chem.rdchem.BondType.SINGLE:   0,
        Chem.rdchem.BondType.DOUBLE:   1,
        Chem.rdchem.BondType.TRIPLE:   2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }

    # Node features ( -dim)
    atom_features = []
    for atom in mol.GetAtoms():
        atom_features.append([
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetNumRadicalElectrons(),
            HYBRIDIZATION.get(atom.GetHybridization(), 6),
            int(atom.GetIsAromatic()),
            atom.GetTotalNumHs(),
            int(atom.IsInRing()),
            atom.GetMass() / 100.0,
            atom.GetValence(Chem.ValenceType.EXPLICIT),         
            atom.GetValence(Chem.ValenceType.IMPLICIT) 
        ])

    x = torch.tensor(atom_features, dtype=torch.float)

    # Edge features (5-dim)
    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index += [[i, j], [j, i]]
        bf = [
            BOND_TYPE.get(bond.GetBondType(), 4),
            bond.GetBondTypeAsDouble(),
            int(bond.GetIsConjugated()),
            int(bond.GetIsAromatic()),
            int(bond.IsInRing()),
        ]
        edge_attr += [bf, bf]

    if edge_index:
        ei = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        ea = torch.tensor(edge_attr, dtype=torch.float)
    else:
        ei = torch.zeros((2, 0), dtype=torch.long)
        ea = torch.zeros((0, 5), dtype=torch.float)

    # Optional 3D coordinates (Uni-Mol style)
    if use_3d:
        data_dict["pos"] = None

        try:
            mol_h = Chem.AddHs(mol)
            if AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3()) == 0:
                AllChem.MMFFOptimizeMolecule(mol_h)
                conf = mol_h.GetConformer()
                # Only keep heavy-atom coords (match non-H mol)
                heavy_idx = [a.GetIdx() for a in mol.GetAtoms()]
                coords = [[conf.GetAtomPosition(i).x,
                        conf.GetAtomPosition(i).y,
                        conf.GetAtomPosition(i).z] for i in heavy_idx]
                pos = torch.tensor(coords, dtype=torch.float)
                data_dict["pos"] = pos
        except Exception:
            pass  # 3D optional; falls back to 2D-only
    
    data_dict.update({
        "x":         x,
        "edge_index": ei,
        "edge_attr":  ea,
        "smiles":     smiles,
        "num_nodes":  x.size(0),
    })

    return Data(
        **data_dict
    )


class CYP450Dataset(Dataset):
    def __init__(self, dataset_name, df, isoforms: list[str] = ISOFORMS):
        self.smiles   = df["smiles"].tolist()
        self.isoforms = list(isoforms)  # ensure list, not dict_keys or other view
        self.labels   = df[self.isoforms].values.astype(float)  # (N, 5) — NaNs preserved
        if self.labels.ndim == 1:
            self.labels = self.labels.reshape(-1, 1)  # guard: single isoform edge case
        self._cache   = {}

        print(f"[Dataset] {len(self.smiles)} samples, {len(isoforms)} isoforms")
        rows = []
        for i, iso in enumerate(isoforms):
            col     = self.labels[:, i]
            valid   = ~np.isnan(col)
            pos     = col[valid].sum()
            neg     = valid.sum() - pos
            print(f"  {iso}: {int(valid.sum())} valid  |  {int(pos)} pos  {int(neg)} neg  |  P/N={pos/neg:.4f}")

            rows.append({
                'isoform': iso,
                'valid':   int(valid.sum()),
                'pos':     int(pos),
                'neg':     int(neg),
                'p/n':     round(pos/neg, 4),
            })

        df_stats = pd.DataFrame(rows).set_index('isoform')
        df_stats.to_csv(f'output/{dataset_name}.csv')

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        if idx not in self._cache:
            graph   = smiles_to_graph(self.smiles[idx])
            graph.y = torch.tensor(self.labels[idx], dtype=torch.float).unsqueeze(0)  # (1, 5)
            self._cache[idx] = graph
        return self._cache[idx]


def collate_fn(batch):
    graphs = Batch.from_data_list(batch)
    labels = torch.stack([d.y for d in batch])   # (B, 5)
    return graphs, labels