

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pandas as pd

import torch
from torch_geometric.loader import DataLoader as GeometricDataLoader

from utils.cyp450_model_new import *
from utils.trainer import *
from utils.baseline_model import *


import matplotlib.pyplot as plt
from collections import defaultdict
import random
import numpy as np
import csv

#set random seeds for reproducibility

if __name__ == '__main__':
    import os
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

    import pandas as pd

    import torch
    from torch_geometric.loader import DataLoader as GeometricDataLoader

    from utils.cyp450_model import *
    from utils.trainer import *
    from utils.baseline_model import *


    import matplotlib.pyplot as plt
    from collections import defaultdict
    import random
    import numpy as np
    import csv

    print(torch.__version__)
    print(torch.version.cuda)
    print(torch.cuda.is_available())
    print(torch.cuda.device_count())
    print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")


    random.seed(645)
    np.random.seed(645)                            # numpy — RDKit featurization uses it
    torch.manual_seed(645)
    torch.cuda.manual_seed_all(645)               # covers multi-GPU, harmless on single/CPU
    torch.backends.cudnn.deterministic = True    # cuDNN picks same algorithm every run
    torch.backends.cudnn.benchmark = False       # disables auto-tuner which is non-deterministic




    # ---------------------------------------------------------------------------
    # Data
    # ---------------------------------------------------------------------------
    df = pd.read_csv('data/CYP450.csv')
    train = df[df["group"] == "training set"]
    test = df[df["group"] == "test set"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = CYP450Dataset('train_data',train, ISOFORMS)
    test_dataset = CYP450Dataset('test_data',test, ISOFORMS)

    train_loader = GeometricDataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = GeometricDataLoader(test_dataset, batch_size=32, shuffle=False)

    pos = (train[ISOFORMS] == 1).sum()
    neg = (train[ISOFORMS] == 0).sum()
    pos_weights = torch.tensor((neg / pos).values, dtype=torch.float).to(device)

    os.makedirs("output", exist_ok=True)

    # ---------------------------------------------------------------------------
    # Loss functions to compare. Add/remove entries here to control the sweep.
    # ---------------------------------------------------------------------------
    loss_configs = {
        "bce_unweighted":     WeightedBCELoss(pos_weights=None),
        "bce_pos_weighted":   WeightedBCELoss(pos_weights=pos_weights),
        "focal_pos_weighted": MaskedFocalLoss(gamma=2.0, pos_weights=pos_weights),
        #"fn_penalized_loss": FalseNegativePenalizedBCELoss(fn_penalty=5),
        #"fp_penalized_loss":FalsePositivePenalizedBCELoss(fp_penalty=5)
    }

    early_stopping = True
    epochs = 30

    # ---------------------------------------------------------------------------
    # Train all three model variants under each loss, save per-loss outputs
    # ---------------------------------------------------------------------------
    overall_best_auc_pr = -1.0
    overall_best_loss_name = None
    overall_best_state = None

    for loss_name, loss_fn in loss_configs.items():
        print(f"\n=== Training sweep for loss: {loss_name} ===")
        loss_fn = loss_fn.to(device)
        tag = safe_name(loss_name)

        train_losses = defaultdict(dict)

        # --- Baseline model ---
        baseline_cfg = BaselineConfig(gnn_hidden=256, gnn_layers=4)
        baseline_model = BaselineModel(cfg=baseline_cfg)
        optimizer = torch.optim.Adam(baseline_model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.4)
        baseline_trainer = Trainer(
            model=baseline_model, epochs=epochs, optimizer=optimizer,
            loss_fn=loss_fn, scheduler=scheduler, device=str(device),
            model_alias=f"baseline_{tag}",
        )
        baseline_loss_list, baseline_metrics = baseline_trainer.train_model(
            train_loader, test_loader, epochs=epochs, early_stopping=early_stopping,
        )
        train_losses["baseline_model"] = {"loss_list": baseline_loss_list, "metrics": baseline_metrics}

        # --- CYP450 model (no boosting) ---
        cyp450_cfg = CYP450Config(gnn_hidden=256, gnn_layers=4, use_3d=True)
        cyp_model = CYP450Model(cfg=cyp450_cfg)
        optimizer = torch.optim.Adam(cyp_model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.4)
        cyp_trainer = Trainer(
            model=cyp_model, epochs=epochs, optimizer=optimizer, loss_fn=loss_fn,
            scheduler=scheduler, device=str(device), pos_weight=pos_weights,
            model_alias=f"cyp450_{tag}",
        )
        cyp_loss_list, cyp_metrics = cyp_trainer.train_model(
            train_loader, test_loader, epochs=epochs, early_stopping=early_stopping,
        )
        train_losses["cyp_model"] = {"loss_list": cyp_loss_list, "metrics": cyp_metrics}

        # --- CYP450 model with boosting head ---
        cyp450_boost_cfg = CYP450Config(gnn_hidden=256, gnn_layers=4, use_3d=True, use_boosting=True)
        boosted_model = CYP450Model(cfg=cyp450_boost_cfg)
        optimizer = torch.optim.Adam(boosted_model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.4)
        boosted_trainer = Trainer(
            model=boosted_model, epochs=epochs, optimizer=optimizer, loss_fn=loss_fn,
            scheduler=scheduler, device=str(device), pos_weight=pos_weights,
            model_alias=f"boost_cyp450_{tag}",
        )
        boosted_loss_list, boosted_metrics = boosted_trainer.train_model(
            train_loader, test_loader, epochs=epochs, early_stopping=early_stopping,
        )
        train_losses["cyp_model_with_boosting"] = {"loss_list": boosted_loss_list, "metrics": boosted_metrics}

        # --- Plot loss curves for this loss function ---
        def pad(lst):
            lst = list(lst)
            return lst + [np.nan] * (epochs - len(lst))

        plt.figure(figsize=(10, 5))
        plt.plot(range(1, epochs + 1), pad(baseline_loss_list), label='Baseline Model')
        plt.plot(range(1, epochs + 1), pad(cyp_loss_list), label='CYP450 Model')
        plt.plot(range(1, epochs + 1), pad(boosted_loss_list), label='CYP450 Model with Boosting')
        plt.title(f'Training Loss Curves — loss={loss_name}')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.savefig(f'output/training_loss_{tag}.png')
        plt.close()

        # --- Save metrics for this loss function ---
        results = pd.concat(
            [
                pd.DataFrame.from_dict(baseline_metrics),
                pd.DataFrame.from_dict(cyp_metrics),
                pd.DataFrame.from_dict(boosted_metrics),
            ],
            axis=1,
            keys=["baseline", "cyp", "cyp_boosted"],
        )
        results.to_csv(f'output/results_{tag}.csv', index=True)

        # --- Save this loss config's model ---
        torch.save(boosted_model.state_dict(), f'output/boosted_{tag}.pt')

        # --- Track overall best across loss configs (mean AUC-PR across isoforms) ---
        avg_auc_pr = np.mean([m["auc_pr"] for m in boosted_metrics.values()])
        print(f"[{loss_name}] mean AUC-PR across isoforms: {avg_auc_pr:.4f}")

        if avg_auc_pr > overall_best_auc_pr:
            overall_best_auc_pr = avg_auc_pr
            overall_best_loss_name = loss_name
            overall_best_state = {k: v.detach().cpu().clone() for k, v in boosted_model.state_dict().items()}

        print(f"Saved output/training_loss_{tag}.png, output/results_{tag}.csv, output/boosted_{tag}.pt")

    # --- Save the single best model across all loss configs ---
    if overall_best_state is not None:
        best_path = 'output/boosted_overall_best.pt'
        torch.save(overall_best_state, best_path)
        print(f"\nOverall best loss config: {overall_best_loss_name} (mean AUC-PR={overall_best_auc_pr:.4f})")
        print(f"Saved overall best model to {best_path}")

    print("\n=== All complete ===")