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

sys.path.append("/home/moso00002/bcosgnn/bcosgnn")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/agg_experiments")

from torch_geometric.utils import to_networkx
from torch.nn import BCEWithLogitsLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau

from GIN_BA2Motif_agg import (
    build_vanilla_model, build_bcos_model, train_one_epoch, evaluate_loader,
    split_train_val_test, make_loader, set_seed, EvalModelAdapter, get_one_hot_degree_clamped
)
from bcosgnn.evaluation import evaluate_auroc, evaluate_jaccard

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

def plot_visualizations(seed, test_dataset, vanilla_model, bcos_model):
    from bcosgnn.evaluation import get_attribution_scores

    motif_size = 5
    np.random.seed(42)
    num_samples = min(5, len(test_dataset))
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)

    eval_bcos = EvalModelAdapter(bcos_model).to(DEVICE)
    eval_vanilla = EvalModelAdapter(vanilla_model).to(DEVICE)

    fig, axes = plt.subplots(3, num_samples, figsize=(4 * num_samples, 10))
    if num_samples == 1:
        axes = np.array(axes).reshape(3, 1)
    plt.subplots_adjust(wspace=0.15, hspace=0.35)
    
    for i, idx in enumerate(indices):
        data = test_dataset[idx]
        data_device = data.to(DEVICE)
        
        # Ground truth nodes
        gt_nodes = get_ground_truth_nodes(data)
        k = min(motif_size, data.num_nodes)
        
        bcos_pred_nodes = set()
        ixg_pred_nodes = set()
        bcos_jaccard = float("nan")
        ixg_jaccard = float("nan")
        
        if k > 0:
            # B-cos
            try:
                bcos_scores, _ = get_attribution_scores(eval_bcos, data_device, method='explain')
                bcos_pred_nodes = set(np.argsort(bcos_scores)[-k:].tolist())
                bcos_union = len(gt_nodes | bcos_pred_nodes)
                bcos_jaccard = len(gt_nodes & bcos_pred_nodes) / bcos_union if bcos_union > 0 else 0.0
            except Exception as e:
                print(f"B-cos explanation failed: {e}")
                
            # InputXGrad
            try:
                ixg_scores, _ = get_attribution_scores(eval_vanilla, data_device, method='input_x_gradient')
                ixg_pred_nodes = set(np.argsort(ixg_scores)[-k:].tolist())
                ixg_union = len(gt_nodes | ixg_pred_nodes)
                ixg_jaccard = len(gt_nodes & ixg_pred_nodes) / ixg_union if ixg_union > 0 else 0.0
            except Exception as e:
                print(f"InputXGrad explanation failed: {e}")
        
        G = to_networkx(data, to_undirected=True)
        pos = nx.spring_layout(G, seed=42)
        
        ax = axes[0, i]
        gt_colors = ['#d62728' if node_id in gt_nodes else '#aec7e8' for node_id in range(data.num_nodes)]
        nx.draw(G, pos, ax=ax, with_labels=False, node_color=gt_colors, node_size=350, edge_color='#555555', width=1.2)
        ax.set_title(f"Graph {idx} - Ground Truth (k={k})")
        
        ax = axes[1, i]
        bcos_colors = get_node_colors(data.num_nodes, gt_nodes, bcos_pred_nodes)
        nx.draw(G, pos, ax=ax, with_labels=False, node_color=bcos_colors, node_size=350, edge_color='#555555', width=1.2)
        ax.set_title(f"Graph {idx} - B-cos (Jaccard={bcos_jaccard:.2f})")

        ax = axes[2, i]
        ixg_colors = get_node_colors(data.num_nodes, gt_nodes, ixg_pred_nodes)
        nx.draw(G, pos, ax=ax, with_labels=False, node_color=ixg_colors, node_size=350, edge_color='#555555', width=1.2)
        ax.set_title(f"Graph {idx} - InputXGrad (Jaccard={ixg_jaccard:.2f})")
        
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#d62728', markersize=15, label='Ground Truth / False Negative'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ca02c', markersize=15, label='True Positive (Correct)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff7f0e', markersize=15, label='False Positive (Wrong Prediction)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#aec7e8', markersize=15, label='True Negative (Background)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.02), 
               frameon=True, fontsize=12, borderpad=1, edgecolor='gray')
    
    plt.tight_layout(rect=[0.05, 0.14, 1, 0.96])
    
    pdf_path = RESULTS_DIR / f"ba2motif_explainer_comparisons_seed_{seed}.pdf"
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f"Saved {pdf_path}")

def train_and_eval_model(experiment_name, build_model_fn, dataset_list, transform,
                         seed, epochs, batch_size, lr, early_stop_patience, min_delta, do_expl_metrics, expl_method):
    print(f"--- Training {experiment_name} (Seed {seed}) ---")
    
    train_data, val_data, test_data = split_train_val_test(dataset_list, seed=seed, test_size=0.2, val_size=0.1)
    train_loader = make_loader(train_data, transform, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(val_data, transform, batch_size=batch_size, shuffle=False)
    test_loader = make_loader(test_data, transform, batch_size=batch_size, shuffle=False)

    model = build_model_fn()
    criterion = BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6)
    
    best_state = None
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    checkpoint_path = MODELS_DIR / f"best_{experiment_name}_seed_{seed}.pt"
    
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_metrics = evaluate_loader(model, val_loader, criterion)
        scheduler.step(val_metrics["loss"])
        
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}")
        
        if (best_val_loss - val_metrics["loss"]) > min_delta:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            torch.save({
                "experiment": experiment_name,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_loss": float(best_val_loss),
                "model_state_dict": best_state,
            }, checkpoint_path)
        else:
            epochs_without_improvement += 1
            
        if epochs_without_improvement >= early_stop_patience:
            print(f"Early stopping at epoch {epoch} (best_epoch={best_epoch}, best_val_loss={best_val_loss:.4f})")
            break
            
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif best_state is not None:
        model.load_state_dict(best_state)
        
    test_metrics = evaluate_loader(model, test_loader, criterion)
    
    if do_expl_metrics:
        # Evaluate explanation metrics on CPU to avoid device mismatch issues in evaluation.py
        eval_model_cpu = EvalModelAdapter(model.cpu()).cpu()
        test_jaccard = float(evaluate_jaccard(eval_model_cpu, test_data, method=expl_method, transform=transform))
        test_expl_auroc = float(evaluate_auroc(eval_model_cpu, test_data, method=expl_method, transform=transform))
        model.to(DEVICE)
    else:
        test_jaccard = float("nan")
        test_expl_auroc = float("nan")
        
    print("\n--- Final Test Metrics ---")
    print(f"Experiment : {experiment_name}")
    print(f"Test Acc   : {test_metrics['acc']:.4f}")
    print(f"Test AUROC : {test_metrics['clf_auroc']:.4f}")
    print(f"Explainer  : {expl_method}")
    print(f"Jaccard    : {test_jaccard:.4f}")
    print(f"Expl AUROC : {test_expl_auroc:.4f}")
    print("--------------------------\n")
    
    # Return transformed test dataset for visualization
    transformed_test_data = [transform(d.clone()) for d in test_data]
    return {
        "experiment": experiment_name,
        "expl_method": expl_method,
        "seed": seed,
        "test_acc": float(test_metrics["acc"]),
        "test_clf_auroc": float(test_metrics["clf_auroc"]),
        "test_jaccard": test_jaccard,
        "test_expl_auroc": test_expl_auroc,
    }, model, transformed_test_data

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
    # BA2Motif uses node_size = max_degree + 1 = 5
    node_size = max_degree + 1
    
    seeds = [0, 1, 2]
    epochs = 200
    batch_size = 64
    lr = 3e-4
    b = 2.0
    early_stop_patience = 25
    min_delta = 1e-4
    
    all_results = []
    
    for seed in seeds:
        print("=" * 60)
        print(f"SEED {seed}")
        print("=" * 60)
        set_seed(seed)
        
        # Train Vanilla GIN (SUM)
        def build_van():
            return build_vanilla_model(node_size, aggr="sum")
        
        van_res, van_model, transformed_test_data = train_and_eval_model("vanilla_gin_sum", build_van, dataset_list, transform,
                                                  seed, epochs, batch_size, lr, early_stop_patience, min_delta, do_expl_metrics=True, expl_method="input_x_gradient")
        
        # Train B-cos GIN (SUM)
        def build_bc():
            return build_bcos_model(node_size, "readout_then_agg", b, "sum")
            
        bc_res, bc_model, _ = train_and_eval_model("bcos_gin_readout_then_agg_sum", build_bc, dataset_list, transform,
                                                seed, epochs, batch_size, lr, early_stop_patience, min_delta, do_expl_metrics=True, expl_method="explain")
        
        all_results.append(van_res)
        all_results.append(bc_res)
        
        # Put models on DEVICE for visualizations
        van_model.to(DEVICE)
        bc_model.to(DEVICE)
        plot_visualizations(seed, transformed_test_data, van_model, bc_model)
        
    df = pl.DataFrame(all_results)
    print("\nAll Results:")
    print(df)
    
    # Calculate Summary
    summary_rows = []
    for exp in ["vanilla_gin_sum", "bcos_gin_readout_then_agg_sum"]:
        exp_df = df.filter(pl.col("experiment") == exp)
        summary_rows.append({
            "experiment": exp,
            "test_acc_mean": exp_df["test_acc"].mean(),
            "test_acc_std": exp_df["test_acc"].std() if len(exp_df) > 1 else 0.0,
            "test_jaccard_mean": exp_df["test_jaccard"].mean(),
            "test_jaccard_std": exp_df["test_jaccard"].std() if len(exp_df) > 1 else 0.0,
            "test_expl_auroc_mean": exp_df["test_expl_auroc"].mean(),
            "test_expl_auroc_std": exp_df["test_expl_auroc"].std() if len(exp_df) > 1 else 0.0,
        })
        
    summary_df = pl.DataFrame(summary_rows)
    print("\nSummary Results:")
    print(summary_df)
    
    df.write_csv(RESULTS_DIR / "ba2motif_baseline_results.csv")
    summary_df.write_csv(RESULTS_DIR / "ba2motif_baseline_summary.csv")
    print("Saved CSV results.")
    
if __name__ == "__main__":
    main()
