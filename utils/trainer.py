import torch
import torch.nn as nn
from typing import Dict, Optional
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as GeometricDataLoader

from sklearn.model_selection import KFold
from sklearn.metrics import \
roc_auc_score, average_precision_score, precision_recall_curve,\
confusion_matrix,  matthews_corrcoef

import loguru
import copy
import numpy as np
import time
import torch.nn.functional as F
import pandas as pd
import re

from .data import ISOFORMS

# ---------------------------------------------------------------------------
# Helper: sanitize a loss name so it's safe to use in a filename
# ---------------------------------------------------------------------------
def safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip().lower())


class MaskedFocalLoss(nn.Module):
    """Focal-loss version of the masked BCE loss, for handling class imbalance
    via down-weighting easy examples rather than (or in addition to) pos_weight."""

    def __init__(self, gamma: float = 2.0, pos_weights: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        if pos_weights is not None:
            self.register_buffer("pos_weights", pos_weights)
        else:
            self.pos_weights = None

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        valid_mask = ~torch.isnan(labels)
        labels_clean = labels.clone()
        labels_clean[~valid_mask] = 0.0

        probs = torch.sigmoid(logits)
        pt = probs * labels_clean + (1 - probs) * (1 - labels_clean)
        focal_weight = (1 - pt).clamp(min=1e-8) ** self.gamma

        if self.pos_weights is not None:
            pw = self.pos_weights.unsqueeze(0).expand_as(logits)
            cls_weight = labels_clean * pw + (1 - labels_clean)
            focal_weight = focal_weight * cls_weight

        loss = F.binary_cross_entropy_with_logits(
            logits, labels_clean, reduction="none"
        ) * focal_weight * valid_mask

        return loss.sum() / valid_mask.sum().clamp(min=1)



class WeightedBCELoss(nn.Module):

    def __init__(self, pos_weights: torch.Tensor | None = None):
        """
        Args:
            pos_weights: (5,) one weight per isoform, or None for uniform weighting.
        """
        super().__init__()
        if pos_weights is not None:
            self.register_buffer("pos_weights", pos_weights)
        else:
            self.pos_weights = None

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, 5)
            labels: (B, 5)  may contain NaN
        Returns:
            scalar loss
        """
        valid_mask   = ~torch.isnan(labels)
        labels_clean = labels.clone()
        labels_clean[~valid_mask] = 0.0

        if self.pos_weights is not None:
            pw     = self.pos_weights.unsqueeze(0).expand_as(logits)  # (B, 5)
            weight = (labels_clean * (pw - 1) + 1) * valid_mask       # (B, 5)
            loss   = F.binary_cross_entropy_with_logits(
                logits, labels_clean, weight=weight, reduction="none"
            )
            return loss.sum() / weight.sum().clamp(min=1)  # normalize by weight sum
        else:
            loss = F.binary_cross_entropy_with_logits(
                logits, labels_clean, reduction="none"
            ) * valid_mask
            return loss.sum() / valid_mask.sum().clamp(min=1)


class FalseNegativePenalizedBCELoss(nn.Module):

    def __init__(self, fn_penalty: float = 5):
        """
        Args:
            fn_penalty: weight multiplier applied specifically to false negatives
                        (true label = 1, predicted probability < 0.5).
        """
        super().__init__()
        self.fn_penalty = fn_penalty

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, 5)
            labels: (B, 5)  may contain NaN
        Returns:
            scalar loss
        """
        valid_mask   = ~torch.isnan(labels)
        labels_clean = labels.clone()
        labels_clean[~valid_mask] = 0.0

        with torch.no_grad():
            probs = torch.sigmoid(logits)
            pred_neg = probs < 0.5
            is_false_negative = (labels_clean == 1) & pred_neg & valid_mask

        weight = torch.where(
            is_false_negative,
            torch.full_like(logits, self.fn_penalty),
            torch.ones_like(logits),
        ) * valid_mask

        loss = F.binary_cross_entropy_with_logits(
            logits, labels_clean, weight=weight, reduction="none"
        )
        return loss.sum() / valid_mask.sum().clamp(min=1)

class FalsePositivePenalizedBCELoss(nn.Module):
    """
    BCE loss that penalizes false positives extra heavily, to push the model
    toward higher precision (fewer false alarms), at some cost to recall.

    A false positive here = true label 0, predicted probability >= 0.5.
    """

    def __init__(self, fp_penalty: float = 2.0):
        """
        Args:
            fp_penalty: weight multiplier applied to false positives.
                        Must be > 1 to actually penalize FP more than other
                        examples (fp_penalty < 1 would do the opposite —
                        down-weight FPs, hurting precision instead).
        """
        super().__init__()
        if fp_penalty <= 1.0:
            raise ValueError(
                f"fp_penalty={fp_penalty} <= 1.0 will down-weight false "
                "positives, not penalize them. Use a value > 1."
            )
        self.fp_penalty = fp_penalty

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, 5)
            labels: (B, 5)  may contain NaN
        Returns:
            scalar loss
        """
        valid_mask   = ~torch.isnan(labels)
        labels_clean = labels.clone()
        labels_clean[~valid_mask] = 0.0

        with torch.no_grad():
            probs = torch.sigmoid(logits)
            pred_pos = probs >= 0.5
            is_false_positive = (labels_clean == 0) & pred_pos & valid_mask

        weight = torch.where(
            is_false_positive,
            torch.full_like(logits, self.fp_penalty),
            torch.ones_like(logits),
        ) * valid_mask

        loss = F.binary_cross_entropy_with_logits(
            logits, labels_clean, weight=weight, reduction="none"
        )
        return loss.sum() / valid_mask.sum().clamp(min=1)

class Trainer():
    """
    Args:
        model:      CYP450Model instance
        optimizer:  e.g. torch.optim.AdamW(model.parameters(), lr=1e-4)
        scheduler:  optional LR scheduler
        device:     'cuda' or 'cpu'
    """

    def __init__(
        self,
        model,
        epochs,
        optimizer: torch.optim.Optimizer,
        scheduler=None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        loss_fn: Optional[nn.Module] = None,
        pos_weight: Optional[torch.Tensor] = None,    
        model_alias: str = None,
    ):
        self.model = model.to(device)
        self.model_alias = model_alias if model_alias else self.model.__class__.__name__
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = torch.device(device)
        self.loss_fn = loss_fn
        self.pos_weight = pos_weight.to(self.device) if pos_weight is not None else None
        self.epochs = epochs
        self.result_df = pd.DataFrame()

        loguru.logger.add("training.log")

    def train_model(self, train_loader: DataLoader, test_loader: Optional[DataLoader] = None, epochs: int = 10, early_stopping: bool = False, patience: int = 5, no_better_threshold:float = 1e-3, test_every = 0) -> Dict[str, float]:
        '''
        test_every:       # if evaluate on test set every x epoches, set to 0 if not want test midway
        '''
        loss_list = []
        loss_not_better = 0
        model_name = self.model_alias
        loss_fn_name = getattr(self.loss_fn, '__name__', self.loss_fn.__class__.__name__)

        loguru.logger.info(f"Starting training for model: {model_name}, loss_fn: {loss_fn_name}, device: {self.device}")
        for epoch in range(1, epochs + 1):
            start = time.time()
            train_loss = self.train_epoch(train_loader)
            end = time.time()
            elapsed = round(end-start, 2)
            loss_list.append(train_loss)

            if loss_list[-1] > (loss_list[-2] if len(loss_list) > 1 else float('inf')) - no_better_threshold:
                loss_not_better += 1
            if early_stopping and loss_not_better >= patience:
                loguru.logger.info(f"Early stopping at epoch {epoch}/{epochs}")
                break

            loguru.logger.info(f"Epoch {epoch}/{epochs} - Train Loss: {train_loss:.4f}\n, model: {self.model.__class__.__name__}, loss_fn: {loss_fn_name}, time elapsed:{elapsed}")

            if test_loader and test_every and epoch % test_every == 0:
                self.evaluate(test_loader, epoch=epoch)

        if test_loader is not None:
            metrics = self.evaluate(test_loader)
            loguru.logger.info(f"Final test Result: {metrics}")

            return loss_list, metrics


    def cross_validate_epoch(self, train_loader):
        if self.k_folds == 0:
            return
        
        # extract dataset from the loader directly
        dataset = train_loader.dataset
        kf = KFold(n_splits=self.k_folds, shuffle=True, random_state=42)
        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(dataset), 1):
            loguru.logger.info(f"\n=== Fold {fold}/{self.k_folds} ===")

            train_subset = torch.utils.data.Subset(dataset, train_idx)
            val_subset   = torch.utils.data.Subset(dataset, val_idx)

            fold_train_loader = GeometricDataLoader(
                train_subset,
                batch_size=train_loader.batch_size,
                shuffle=True,
            )
            fold_test_loader = GeometricDataLoader(
                val_subset,
                batch_size=train_loader.batch_size,
                shuffle=False,
            )

            # fresh model + optimizer each fold
            model     = copy.deepcopy(self.model)
            optimizer = copy.deepcopy(self.optimizer)
            # reset optimizer state
            optimizer.__setstate__({'state': {}, 'param_groups': optimizer.param_groups})

            fold_trainer = Trainer(
                model=model,
                epochs=self.epochs,
                optimizer=optimizer,
                device=str(self.device),
                loss_fn=self.loss_fn,
                pos_weight=self.pos_weight,
            )

            metrics = fold_trainer.evaluate(fold_test_loader)
            fold_metrics.append(metrics)
            loguru.logger.info(f"    Fold {fold} metrics: {metrics}, model: {self.model.__class__.__name__}")




    def train_epoch(self, loader) -> float:
        self.model.train()
        total_loss, n = 0.0, 0

        for mol_batch in loader:
            mol_batch = mol_batch.to(self.device)
            labels = mol_batch.y                 
            labels = mol_batch.y.view(-1, 5)         # (B, 5), NaN allowed

            logits, _ = self.model(mol_batch)             # (B, 5)

            # loss_fn should already hacdle nan value
            loss = self.loss_fn(logits, labels)

            self.optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item() * labels.size(0)
            n += labels.size(0)

        if self.scheduler is not None:
            self.scheduler.step()

        return total_loss / n



    @torch.no_grad()
    def evaluate(self, loader, epoch=None) -> Dict[str, float]:
        self.model.eval()
        all_probs  = []
        all_labels = []

        for mol_batch in loader:
            mol_batch = mol_batch.to(self.device)
            _, probs = self.model(mol_batch)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(mol_batch.y.view(-1, 5).cpu().numpy())

        all_probs  = np.concatenate(all_probs,  axis=0)   # (N, 5)
        all_labels = np.concatenate(all_labels, axis=0)   # (N, 5)

        metrics = {}

        for i, iso in enumerate(ISOFORMS):
            mask = ~np.isnan(all_labels[:, i])
            if mask.sum() == 0:
                continue

            y_true = all_labels[mask, i]
            y_prob = all_probs[mask, i]

            auc_roc = roc_auc_score(y_true, y_prob)
            auc_pr  = average_precision_score(y_true, y_prob)

            precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            best_idx  = np.argmax(f1_scores)

            best_threshold = thresholds[best_idx]
            y_pred = (y_prob >= best_threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            mcc = matthews_corrcoef(y_true, y_pred)
            metrics[iso] = {
                'auc_roc':    round(auc_roc, 4),
                'auc_pr':     round(auc_pr, 4),
                'best_f1':    round(f1_scores[best_idx], 4),
                'threshold':  round(best_threshold, 4),
                'precision':  round(precision[best_idx], 4),
                'recall':     round(recall[best_idx], 4),
                'accuracy':   round((tp + tn) / (tp + tn + fp + fn), 4),
                'MCC': round(mcc, 4),
                'tp': int(tp), 'tn': int(tn), 'n': int(mask.sum()),
                'epoch': epoch
            }

        metrics_df = pd.DataFrame.from_dict(metrics, orient="index")
        self.result_df = pd.concat([self.result_df, metrics_df],axis=0)

        return metrics

