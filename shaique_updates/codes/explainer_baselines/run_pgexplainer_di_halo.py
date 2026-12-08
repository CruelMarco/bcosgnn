import os
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib'

import sys
import functools
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import polars as pl
import networkx as nx
import matplotlib.pyplot as plt
from tqdm import tqdm

from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.explain import Explainer, PGExplainer
from torch_geometric.data import InMemoryDataset

sys.path.append("/home/moso00002/bcosgnn/bcosgnn")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/agg_experiments")

from bcosgnn.evaluation import get_pyg_explainer_scores

from GINE_Di_Halo_agg import (
    build_vanilla_model, train_one_epoch, evaluate_loader,
    split_train_val_test, make_loader, set_seed
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/explainer_baselines")
MODELS_DIR = BASE_DIR / "saved_models"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

class ZincProcessedDataset(InMemoryDataset):
    def __init__(self, root, transform=None, pre_transform=None):
        super().__init__(root, transform, pre_transform)
        data_path = Path(self.processed_dir) / "data.pt"
        try:
            self.data, self.slices = torch.load(data_path, weights_only=False)
        except TypeError:
            self.data, self.slices = torch.load(data_path)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ["data.pt"]

    def download(self):
        return None

    def process(self):
        return None

def get_node_colors(num_nodes, gt_nodes, pred_nodes):
    colors = []
    for node_id in range(num_nodes):
        if node_id in pred_nodes and node_id in gt_nodes:
            colors.append('#2ca02c')  # Green (True Positive)
        elif node_id in pred_nodes:
            colors.append('#ff7f0e')  # Orange (False Positive)
        elif node_id in gt_nodes:
            colors.append('#d62728')  # Red (False Negative / Missed)
        else:
            colors.append('#aec7e8')  # Light Blue (True Negative)
    return colors

def get_ground_truth_nodes(data):
    if not hasattr(data, "node_mask") or data.node_mask is None:
        return set()
    gt_np = data.node_mask.detach().cpu().numpy().reshape(-1)
    return set(np.where(gt_np > 0)[0].tolist())

def evaluate_pgexplainer(explainer, model, dataset, k_fixed=None):
    jaccard_list = []
    auroc_list = []
    
    from sklearn.metrics import roc_auc_score
    
    for i, data in enumerate(dataset):
        data_dev = data.to(DEVICE)
        target = int(data_dev.y.item())
        
        try:
            scores, _ = get_pyg_explainer_scores(explainer, model, data_dev, target=target)
            gt_nodes = get_ground_truth_nodes(data)
            
            if len(gt_nodes) == 0:
                continue
                
            k = k_fixed if k_fixed is not None else len(gt_nodes)
            k = min(k, data.num_nodes)
            
            pred_nodes = set(np.argsort(scores)[-k:].tolist())
            union_len = len(gt_nodes | pred_nodes)
            jaccard = len(gt_nodes & pred_nodes) / union_len if union_len > 0 else 0.0
            jaccard_list.append(jaccard)
            
            gt_binary = np.zeros(data.num_nodes)
            gt_binary[list(gt_nodes)] = 1
            
            if len(np.unique(gt_binary)) > 1:
                auroc = roc_auc_score(gt_binary, scores)
                auroc_list.append(auroc)
                
        except Exception as e:
            print(f"PGExplainer explanation failed: {e}")
            pass
            
    return np.mean(auroc_list), np.mean(jaccard_list)

def main():
    data_path = "/home/moso00002/bcosgnn/bcosgnn/shaique_updates/data/Di_Halo_Benzene"
    dataset = ZincProcessedDataset(root=data_path)
    
    seeds = [0, 1, 2]
    epochs = 200
    batch_size = 64
    lr = 3e-4
    early_stop_patience = 25
    min_delta = 1e-4
    
    all_results = []
    
    for seed in seeds:
        print("=" * 60)
        print(f"SEED {seed} - PGExplainer DiHalo")
        print("=" * 60)
        set_seed(seed)
        
        train_idx, val_idx, test_idx = split_train_val_test(dataset, seed=seed, test_size=0.1, val_size=0.1)
        train_loader = make_loader(train_idx, dataset, batch_size=batch_size, shuffle=True)
        val_loader = make_loader(val_idx, dataset, batch_size=batch_size, shuffle=False)
        test_loader = make_loader(test_idx, dataset, batch_size=batch_size, shuffle=False)
        test_dataset = [dataset[int(i)] for i in test_idx]
        
        # 1. Train Vanilla Model
        print("--- Training Base Vanilla GINE ---")
        model = build_vanilla_model(
            node_size=dataset.num_node_features,
            edge_size=dataset.num_edge_features,
            hidden_dim=64,
            num_classes=dataset.num_classes,
            aggr="sum"
        )
        criterion = CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6)
        
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        best_state = None
        
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
            val_metrics = evaluate_loader(model, val_loader, criterion, dataset.num_classes)
            scheduler.step(val_metrics["loss"])
            
            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch:03d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}")
            
            if (best_val_loss - val_metrics["loss"]) > min_delta:
                best_val_loss = val_metrics["loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                
            if epochs_without_improvement >= early_stop_patience:
                break
                
        model.load_state_dict(best_state)
        test_metrics = evaluate_loader(model, test_loader, criterion, dataset.num_classes)
        print(f"Base Model Test Acc: {test_metrics['acc']:.4f}")
        
        # 2. Train PGExplainer
        print("--- Training PGExplainer ---")
        explainer = Explainer(
            model=model,
            algorithm=PGExplainer(epochs=100, lr=0.003).to(DEVICE),
            explanation_type='phenomenon',
            edge_mask_type='object',
            model_config=dict(
                mode='multiclass_classification',
                task_level='graph',
                return_type='raw',
            ),
        )
        
        for epoch in range(100):
            epoch_loss = 0
            for batch in train_loader:
                batch = batch.to(DEVICE)
                loss = explainer.algorithm.train(
                    epoch, model, batch.x, batch.edge_index, target=batch.y, batch=batch.batch,
                    edge_attr=batch.edge_attr
                )
                epoch_loss += loss
            if epoch % 10 == 0:
                print(f"PGExplainer Epoch {epoch} Loss: {epoch_loss:.4f}")
                
        # 3. Evaluate PGExplainer
        print("Evaluating PGExplainer on Test Set...")
        expl_auroc, jaccard = evaluate_pgexplainer(explainer, model, test_dataset)
        
        print("\n--- Final Test Metrics ---")
        print(f"Experiment : PGExplainer_DiHalo")
        print(f"Test Acc   : {test_metrics['acc']:.4f}")
        print(f"Jaccard    : {jaccard:.4f}")
        print(f"Expl AUROC : {expl_auroc:.4f}")
        
        all_results.append({
            "experiment": "pgexplainer_di_halo",
            "seed": seed,
            "test_acc": test_metrics["acc"],
            "test_clf_auroc": test_metrics["clf_auroc"],
            "test_jaccard": jaccard,
            "test_expl_auroc": expl_auroc
        })
        
    df = pl.DataFrame(all_results)
    print("\nAll Results:")
    print(df)
    
    out_csv = RESULTS_DIR / "pgexplainer_di_halo_results.csv"
    df.write_csv(out_csv)
    print("Done!")

if __name__ == "__main__":
    main()
