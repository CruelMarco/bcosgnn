import sys
import os
import functools
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import polars as pl
import networkx as nx
import matplotlib.pyplot as plt
from tqdm import tqdm

# Your cluster paths
sys.path.append("/home/moso00002/bcosgnn/bcosgnn")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/agg_experiments")

from torch_geometric.utils import to_networkx
from torch.nn import BCEWithLogitsLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.explain import Explainer, PGExplainer

from GIN_BA2Motif_agg import (
    build_vanilla_model, train_one_epoch, evaluate_loader,
    split_train_val_test, make_loader, set_seed, EvalModelAdapter, get_one_hot_degree_clamped
)
from bcosgnn.evaluation import evaluate_auroc, evaluate_jaccard, get_pyg_explainer_scores

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/explainer_baselines")
MODELS_DIR = BASE_DIR / "saved_models"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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

def plot_visualizations(seed, test_dataset, model, explainer):
    motif_size = 5
    np.random.seed(42)
    num_samples = min(5, len(test_dataset))
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)

    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 7))
    if num_samples == 1:
        axes = np.array(axes).reshape(2, 1)
    plt.subplots_adjust(wspace=0.15, hspace=0.35)
    
    for i, idx in enumerate(indices):
        data = test_dataset[idx]
        data_device = data.clone().to(DEVICE)
        
        gt_nodes = get_ground_truth_nodes(data)
        k = min(motif_size, data.num_nodes)
        
        pg_pred_nodes = set()
        pg_jaccard = float("nan")
        
        if k > 0:
            try:
                pg_scores, _ = get_pyg_explainer_scores(explainer, model, data_device, target=int(data_device.y.item()))
                pg_pred_nodes = set(np.argsort(pg_scores)[-k:].tolist())
                pg_union = len(gt_nodes | pg_pred_nodes)
                pg_jaccard = len(gt_nodes & pg_pred_nodes) / pg_union if pg_union > 0 else 0.0
            except Exception as e:
                print(f"Visualization explanation failed for graph {idx}: {e}")
        
        G = to_networkx(data, to_undirected=True)
        pos = nx.spring_layout(G, seed=42)
        
        ax = axes[0, i]
        gt_colors = ['#d62728' if node_id in gt_nodes else '#aec7e8' for node_id in range(data.num_nodes)]
        nx.draw(G, pos, ax=ax, with_labels=False, node_color=gt_colors, node_size=350, edge_color='#555555', width=1.2)
        ax.set_title(f"Graph {idx} - Ground Truth (k={k})")
        
        ax = axes[1, i]
        pg_colors = get_node_colors(data.num_nodes, gt_nodes, pg_pred_nodes)
        nx.draw(G, pos, ax=ax, with_labels=False, node_color=pg_colors, node_size=350, edge_color='#555555', width=1.2)
        ax.set_title(f"Graph {idx} - PGExplainer (Jaccard={pg_jaccard:.2f})")

    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#d62728', markersize=15, label='Ground Truth / False Negative'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ca02c', markersize=15, label='True Positive (Correct)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff7f0e', markersize=15, label='False Positive (Wrong Prediction)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#aec7e8', markersize=15, label='True Negative (Background)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.02), 
               frameon=True, fontsize=12, borderpad=1, edgecolor='gray')
    
    plt.tight_layout(rect=[0.05, 0.14, 1, 0.96])
    
    pdf_path = RESULTS_DIR / f"ba2motif_pgexplainer_comparisons_seed_{seed}.pdf"
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f"Saved {pdf_path}")

def evaluate_pgexplainer(explainer, model, test_data, transform):
    print("Evaluating PGExplainer on Test Set...")
    auroc_list = []
    jaccard_list = []
    k_motif = 5
    failures = 0
    
    for data in tqdm(test_data):
        data = transform(data.clone())
        data_dev = data.to(DEVICE)
        target = int(data_dev.y.item())
        try:
            scores, _ = get_pyg_explainer_scores(explainer, model, data_dev, target=target)
            gt_nodes = get_ground_truth_nodes(data)
            if len(gt_nodes) == 0:
                continue
                
            gt_mask = np.zeros(data.num_nodes)
            gt_mask[list(gt_nodes)] = 1
            
            if len(np.unique(gt_mask)) > 1:
                from sklearn.metrics import roc_auc_score
                auroc_list.append(roc_auc_score(gt_mask, scores))
            
            pred_nodes = set(np.argsort(scores)[-k_motif:].tolist())
            union = len(gt_nodes | pred_nodes)
            jacc = len(gt_nodes & pred_nodes) / union if union > 0 else 0.0
            jaccard_list.append(jacc)
        except Exception as e:
            failures += 1
            
    if failures > 0:
        print(f"\nWarning: Explainer failed on {failures}/{len(test_data)} graphs.")
        
    return np.mean(auroc_list), np.mean(jaccard_list)

def main():
    data_path = Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/data/Custom_BA2Motif/custom_ba2motif_dataset.pt")
    dataset_list = torch.load(data_path, weights_only=False, map_location="cpu")
    
    for i, data in enumerate(dataset_list):
        data.y = torch.tensor([0]) if i < 500 else torch.tensor([1])
        data.x = torch.ones((data.num_nodes, 1))
        if not hasattr(data, "edge_attr"):
            data.edge_attr = None

    max_degree = 4
    transform = functools.partial(get_one_hot_degree_clamped, max_degree=max_degree)
    node_size = max_degree + 1
    
    seeds = [0, 1, 2]
    epochs = 200
    batch_size = 64
    lr = 3e-4
    early_stop_patience = 25
    min_delta = 1e-4
    
    all_results = []
    
    for seed in seeds:
        print("=" * 60)
        print(f"SEED {seed} - PGExplainer BA2Motif")
        print("=" * 60)
        set_seed(seed)
        
        train_data, val_data, test_data = split_train_val_test(dataset_list, seed=seed, test_size=0.2, val_size=0.1)
        train_loader = make_loader(train_data, transform, batch_size=batch_size, shuffle=True)
        val_loader = make_loader(val_data, transform, batch_size=batch_size, shuffle=False)
        test_loader = make_loader(test_data, transform, batch_size=batch_size, shuffle=False)

        model = build_vanilla_model(node_size, aggr="sum").to(DEVICE)
        criterion = BCEWithLogitsLossLoss() if 'BCEWithLogitsLossLoss' in locals() else BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6)
        
        best_state = None
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        
        # 1. Train Vanilla Model
        print("--- Training Base Vanilla GIN ---")
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
            val_metrics = evaluate_loader(model, val_loader, criterion)
            scheduler.step(val_metrics["loss"])
            
            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch:03d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f}")
            
            if (best_val_loss - val_metrics["loss"]) > min_delta:
                best_val_loss = val_metrics["loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                
            if epochs_without_improvement >= early_stop_patience:
                break
                
        model.load_state_dict(best_state)
        test_metrics = evaluate_loader(model, test_loader, criterion)
        print(f"Base Model Test Acc: {test_metrics['acc']:.4f}")
        
        # =====================================================================
        # 1.5 DIAGNOSTIC TEST
        # =====================================================================
        print("--- Diagnostic Test: Evaluating Without Edges ---")
        edge_free_data = []
        for d in test_data:
            d_clone = transform(d.clone())
            d_clone.edge_index = torch.empty((2, 0), dtype=torch.long)
            if hasattr(d_clone, 'edge_attr') and d_clone.edge_attr is not None:
                d_clone.edge_attr = torch.empty((0, d_clone.edge_attr.size(1)), dtype=torch.float32)
            edge_free_data.append(d_clone)
            
        edge_free_loader = make_loader(edge_free_data, lambda x: x, batch_size=batch_size, shuffle=False)
        edge_free_metrics = evaluate_loader(model, edge_free_loader, criterion)
        
        print(f"Accuracy WITH edges   : {test_metrics['acc']:.4f}")
        print(f"Accuracy WITHOUT edges: {edge_free_metrics['acc']:.4f}")
        # =====================================================================
        
        # 2. Train PGExplainer (Coefficients Adjusted)
        print("--- Training PGExplainer ---")
        explainer = Explainer(
            model=model,
            algorithm=PGExplainer(
                epochs=100, 
                lr=0.003, 
                coeffs={'edge_size': 0, 'edge_ent': 0}
            ).to(DEVICE),
            explanation_type='phenomenon',
            edge_mask_type='object',
            model_config=dict(
                mode='binary_classification',
                task_level='graph',
                return_type='raw',
            ),
        )
        
        explainer_train_data = [d for d in train_data if d.y.item() == 1]
        explainer_train_loader = make_loader(explainer_train_data, transform, batch_size=batch_size, shuffle=True)
        
        for epoch in range(100):
            epoch_loss = 0
            for batch in explainer_train_loader:
                batch = batch.to(DEVICE)
                safe_taret = batch.y.view(-1, 1).float()
                loss = explainer.algorithm.train(
                    epoch, model, batch.x, batch.edge_index, target=safe_taret, batch=batch.batch
                )
                epoch_loss += loss
            if epoch % 10 == 0:
                print(f"PGExplainer Epoch {epoch} Loss: {epoch_loss:.4f}")
                
        # =====================================================================
        # Sanity Check: Inspect Raw Explainer Scores
        # =====================================================================

        print("--- Sanity Check: Explainer Scores ---")
        sample_data = next(d for d in test_data if d.y.item() == 1)
        sample_device = transform(sample_data.clone()).to(DEVICE)
        try:
            scores, _ = get_pyg_explainer_scores(explainer, model, sample_device, target=1)
            print(f"Sample node scores - Max: {scores.max():.4f}, Min: {scores.min():.4f}, Mean: {scores.mean():.4f}")
        except Exception as e:
            print(f"Sanity check failed: {e}")
        # =====================================================================

        # 3. Evaluate PGExplainer
        test_expl_auroc, test_jaccard = evaluate_pgexplainer(explainer, model, test_data, transform)
        
        print("\n--- Final Test Metrics ---")
        print(f"Experiment : PGExplainer_BA2Motif")
        print(f"Test Acc   : {test_metrics['acc']:.4f}")
        print(f"Jaccard    : {test_jaccard:.4f}")
        print(f"Expl AUROC : {test_expl_auroc:.4f}")
        
        all_results.append({
            "experiment": "pgexplainer_ba2motif",
            "seed": seed,
            "test_acc": float(test_metrics["acc"]),
            "test_clf_auroc": float(test_metrics["clf_auroc"]),
            "test_jaccard": test_jaccard,
            "test_expl_auroc": test_expl_auroc,
            "edge_free_acc": float(edge_free_metrics["acc"])
        })
        
        # 4. Visualizations
        transformed_test_data = [transform(d.clone()) for d in test_data]
        plot_visualizations(seed, transformed_test_data, model, explainer)
        
    df = pl.DataFrame(all_results)
    print("\nAll Results:")
    print(df)
    df.write_csv(RESULTS_DIR / "pgexplainer_ba2motif_results.csv")
    print("Done!")
    
if __name__ == "__main__":
    main()