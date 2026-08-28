# A Multi-Task, Protein-Conditioned Graph Neural Network for CYP450 Inhibition Prediction

## Abstract

Cytochrome P450 (CYP450) enzymes are the primary catalysts of oxidative drug metabolism in humans, and inhibition of any of the five major isoforms — CYP1A2, CYP2C9, CYP2C19, CYP2D6, and CYP3A4 — is a leading cause of adverse drug–drug interactions. This work presents a multi-task deep learning framework that predicts, for a single small-molecule input, its inhibitory activity against all five isoforms simultaneously. Rather than training five independent classifiers, the model conditions its predictions on a learned representation of each enzyme's amino-acid sequence, allowing information to be shared across isoforms while still producing isoform-specific outputs. The architecture combines a graph neural network (GNN) molecular encoder, a pretrained protein language model (ESM-2) encoder, and a cross-attention fusion mechanism, and is compared against a molecule-only baseline and a boosting-ensemble variant of the same architecture.

---

## 1. Problem Formulation

Given a small molecule represented by its SMILES string $s$ and a set of $N=5$ CYP450 isoforms $\{e_1, \dots, e_N\}$, the task is framed as multi-task, multi-label binary classification:

$$
\hat{y}_i = f(s, e_i) \in [0, 1], \quad i = 1, \dots, N
$$

where $\hat{y}_i$ is the predicted probability that the molecule inhibits isoform $e_i$. Labels are frequently missing for a subset of isoforms per compound (not every molecule has been assayed against every enzyme), so the label matrix $Y \in \{0, 1, \text{NaN}\}^{B \times N}$ is sparse, and the loss function must mask out missing entries rather than treating them as negatives.

---

## 2. Data Representation

### 2.1 Molecular Graphs

Each SMILES string is parsed with RDKit and converted into a PyTorch Geometric `Data` object. Atoms are represented as node feature vectors of dimension 11, encoding atomic number, degree, formal charge, radical electron count, hybridization state, aromaticity, implicit hydrogen count, ring membership, atomic mass (scaled), and explicit/implicit valence. Bonds are represented as 5-dimensional edge features encoding bond type, bond order, conjugation, aromaticity, and ring membership. Graphs are undirected — each bond contributes two directed edges. An optional 3D branch can additionally embed a conformer with RDKit's ETKDG algorithm and MMFF94 force-field optimization, retaining heavy-atom coordinates for downstream geometric featurization, although this branch is disabled by default.

### 2.2 Protein Sequences

The five isoform target sequences are retrieved programmatically from UniProt (accessions P05177, P33261, P11712, P10635, and P08684 for CYP1A2, CYP2C19, CYP2C9, CYP2D6, and CYP3A4 respectively) via the UniProt REST FASTA endpoint, and are cached locally to avoid repeated network calls.

### 2.3 Dataset and Collation

The `CYP450Dataset` class wraps a pandas DataFrame, lazily converting each SMILES entry into a molecular graph on first access and caching the result. Labels are stored as a `(N_samples, 5)` float array with `NaN` preserved for missing assay results. A custom `collate_fn` batches individual graphs into a single disjoint-union `Batch` object and stacks the corresponding label vectors.

---

## 3. Model Architecture

Three model variants are implemented and evaluated: a **baseline** GNN classifier, a **protein-conditioned fusion model**, and a **boosting-ensemble** variant of the fusion model. All three share a common molecular graph encoder design based on `TransformerConv`.

### 3.1 Shared Building Block: The GNN Block

Each `GNNBlock` applies one layer of graph-transformer-style message passing (`TransformerConv`, multi-head attention over graph edges with edge-feature conditioning), followed by a residual connection and layer normalization:

$$
h' = \text{LayerNorm}\big(\text{TransformerConv}(h, E) + \text{Proj}(h)\big)
$$

where `Proj` is an identity map when input and output dimensions match, and a linear projection otherwise. Node and edge features are first linearly projected into a shared hidden dimension before being passed through a stack of these blocks.

### 3.2 Baseline Model

The baseline model (`BaselineModel`) consists purely of a molecular GNN encoder and a multi-layer perceptron head; it has no access to protein sequence information and cannot distinguish between isoforms except through five independent output units. Its architecture is:

1. Linear projection of atom (11-d) and bond (5-d) features into a shared hidden dimension (default 512).
2. A stack of `GNNBlock` layers (default 6), each with multi-head `TransformerConv` attention (4 heads).
3. Global mean pooling over all atoms in each graph to obtain a single molecule-level embedding.
4. A 3-layer MLP head (with ReLU activations and dropout) that maps the pooled embedding directly to 5 output logits, one per isoform.

This architecture serves as an ablation: since the five output heads share the entire network except the final linear layer, the baseline can only encode isoform-specific behavior in that last layer, and cannot leverage any explicit notion of enzyme identity or protein structure.

### 3.3 Protein-Conditioned Fusion Model (`CYP450Model`)

The full model extends the baseline by explicitly encoding each target enzyme and fusing that representation with the molecular embedding via cross-attention, before a shared classification head produces per-isoform predictions. It is composed of four sub-modules.

#### 3.3.1 Molecule Encoder

Structurally identical in its 2D branch to the baseline's GNN stack (linear projection → stack of `GNNBlock` layers), the `MoleculeEncoder` differs in its readout: instead of mean pooling alone, it concatenates **mean** and **sum** pooled node representations and passes the concatenation through a linear layer, SiLU activation, and layer normalization to produce the final molecule embedding. This dual-pooling readout preserves both a size-normalized and a size-sensitive summary of the molecular graph. An optional `Conformer3DEncoder` branch (Uni-Mol-inspired) can additionally process 3D atomic coordinates through centroid-relative distance/angle features and attention pooling, fusing the resulting embedding with the 2D embedding via a gated merge layer; this branch is disabled in the reported configuration (`use_3d=False`).

#### 3.3.2 Protein Encoder

The `ProteinEncoder` wraps a pretrained ESM-2 protein language model (default: `facebook/esm2_t6_8M_UR50D`) loaded via HuggingFace `transformers`. For each isoform sequence, the encoder:

1. Tokenizes and forward-passes the sequence through ESM-2 with `output_hidden_states=True`.
2. Extracts the hidden state at a configurable transformer layer (default layer 6).
3. Performs attention-mask-aware mean pooling across sequence positions to obtain a fixed-size protein embedding.
4. Projects this embedding through a linear layer, SiLU activation, and layer normalization into the shared `prot_embed_dim` space.

Because the five isoform sequences do not change across batches, their embeddings are computed once and cached (`get_protein_embeddings`); the ESM-2 backbone itself is frozen by default (`freeze_esm=True`), so only the small projection head is trained end-to-end.

#### 3.3.3 Fusion Module

The `FusionModule` performs multi-head cross-attention in which the **protein embeddings act as queries** and the **molecule embedding acts as keys and values**, computed independently for every isoform in parallel:

$$
Q = W_Q\, e_i, \qquad K = V = W_K\, m,\qquad
\text{Attn}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V
$$

The resulting attended representation is layer-normalized, concatenated with the (broadcast) molecule embedding, and passed through a final projection block (linear → SiLU → LayerNorm → dropout), yielding a fused tensor of shape `(batch, n_isoforms, fusion_dim)`. This design allows each isoform's query to attend differently to the same molecule, producing isoform-specific fused representations from a single shared molecular embedding.

#### 3.3.4 Classification Head

The standard head (`CYP450Head`) applies a shared MLP trunk to every isoform slot (batch and isoform dimensions are flattened, processed jointly, and reshaped), followed by **one independent linear output unit per isoform**. This design shares low-level feature transformation across isoforms while still allowing isoform-specific decision boundaries.

### 3.4 Boosting-Ensemble Variant (`CYP450BoostHead`)

An alternative head replaces the single shared MLP trunk with a sequential ensemble of $K$ (default 5) weak MLP learners in a gradient-boosting-inspired scheme. The first learner consumes the fused representation directly; each subsequent learner additionally receives the previous cumulative logits as a residual signal, concatenated onto its input. Learner outputs are combined via a softmax-normalized, learnable weighted sum:

$$
\text{logits} = \sum_{k=1}^{K} \text{softmax}(w)_k \cdot h_k(x^{(k)})
$$

This variant is selected via `CYP450Config(use_boosting=True)` and is trained and evaluated alongside the baseline and the standard fusion model for comparison.

### 3.5 Alternative Architectures Explored

A separate module (`zonwoo_GTransCYPs.py`) implements three additional molecule-only GNN architectures used for earlier architecture comparisons:

- **GTransCYPs** — a deeper stack of `TransformerConv` layers with `beta`-gated skip connections, batch normalization, and global attention pooling (`GlobalAttention`) rather than mean/sum pooling; local representations from every layer are summed before pooling.

This serve as single-task, molecule-only reference points against which the multi-task, protein-conditioned architecture can be benchmarked.

---

## 4. Loss

We employ BaseBCELoss and other kinds of loesses with different focuses:

MaskedFocalLoss — a focal-loss variant of masked BCE that down-weights easy/confident predictions (via the (1-pt)^gamma term) so the model focuses more on hard examples, while ignoring NaN-labeled isoforms and optionally applying per-isoform class weights.

WeightedBCELoss — standard masked BCE-with-logits where positive examples for each isoform can be up-weighted by a per-isoform pos_weight to counter class imbalance, with NaN labels excluded from the loss via a validity mask.

FalseNegativePenalizedBCELoss (the one actually used in main.py) — masked BCE-with-logits that applies an extra penalty weight (fn_penalty) specifically to predictions that are false negatives (true label = 1 but predicted probability < 0.5), so the model is pushed harder to avoid missing true inhibitors.

---

## 5. Result

We evaluated three models on the held-out CYP450 inhibition test set across five isoforms (CYP1A2, CYP2C19, CYP2C9, CYP2D6, CYP3A4): a baseline GNN model, our full CYP450 model (which adds an ESM-2 protein encoder and cross-attention fusion between molecule and protein embeddings), and a boosted ensemble variant of that fusion model. We also compared against GTransCYPs, a published single-task 2D graph model trained separately per isoform.

The fusion-based CYP450 model consistently outperformed the baseline across all isoforms and all metrics, including AUC-ROC, AUC-PR, F1, accuracy, and Matthews correlation coefficient. This supports the core premise of the work: explicitly conditioning predictions on protein sequence identity, rather than relying on molecule structure alone, provides meaningful additional signal for isoform-specific inhibition prediction. The improvement was most pronounced for isoforms with sparser or more imbalanced training data, such as CYP2C9 and CYP3A4, where a shared multi-task representation appears to help the model generalize better than a molecule-only encoder can on its own.

Adding boosting on top of the fusion model produced a further, smaller improvement on average, though its benefit varied by isoform — it helped most on the harder-to-classify isoforms while offering little to no gain on the easier ones. This is consistent with boosting's typical role of reducing variance on harder decision boundaries rather than uniformly lifting performance everywhere.

We also compare our model with published model(Zonwoo's GTransCYPs), our approach was competitive overall. 
But our model enjoys less training time because of a signicficantly smaller input shape and by training a single model to predict a 1x5 vector instead of training 5 different one on a per-isoform basis.
