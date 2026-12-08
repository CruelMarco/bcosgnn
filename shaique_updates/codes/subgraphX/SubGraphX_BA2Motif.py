import sys
import os
import functools
import time
from pathlib import Path
import torch
import numpy as np
import polars as pl
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_auc_score
from torch.nn import BCEWithLogitsLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.utils import to_networkx

sys.path.append("/home/moso00002/bcosgnn/bcosgnn")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/agg_experiments")

from GIN_BA2Motif_agg import (
    build_vanilla_model, train_one_epoch, evaluate_loader,
    split_train_val_test, make_loader, set_seed, EvalModelAdapter, get_one_hot_degree_clamped
)

from subgraphx_core import SubGraphXExplainer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCRIPT_DIR = Path(__file__).resolve().parent
SAVED_MODELS_DIR = SCRIPT_DIR / "saved_models"
RESULTS_DIR = SCRIPT_DIR / "results"
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _sync_if_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_test_inference_total(model, test_loader):
    model.eval()
    _sync_if_cuda()
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(DEVICE)
            _ = model(batch.x, batch.edge_index, batch.batch)
    _sync_if_cuda()
    return time.perf_counter() - t0


def get_ground_truth_nodes(data):
    if hasattr(data, "explanation_mask") and data.explanation_mask is not None:
        gt_mask = data.explanation_mask.squeeze().detach().cpu().numpy()
    elif hasattr(data, "explaination_mask") and data.explaination_mask is not None:
        gt_mask = data.explaination_mask.squeeze().detach().cpu().numpy()
    elif hasattr(data, "node_mask") and data.node_mask is not None:
        gt_mask = data.node_mask.squeeze().detach().cpu().numpy()
    else:
        return set()
    return set(np.where(gt_mask > 0)[0].tolist())


def get_node_colors(num_nodes, gt_nodes, pred_nodes):
    colors = []
    for node_id in range(num_nodes):
        if node_id in pred_nodes and node_id in gt_nodes:
            colors.append("#2ca02c")
        elif node_id in pred_nodes:
            colors.append("#ff7f0e")
        elif node_id in gt_nodes:
            colors.append("#d62728")
        else:
            colors.append("#aec7e8")
    return colors


def plot_subgraphx_visualizations(seed, test_data, transform, model, num_samples=5):
    np.random.seed(42)
    sample_count = min(num_samples, len(test_data))
    if sample_count == 0:
        print("No test graphs available for SubGraphX visualization.")
        return

    indices = np.random.choice(len(test_data), sample_count, replace=False)
    model.eval()
    explainer = SubGraphXExplainer(
        model=model,
        num_classes=1,
        max_steps=30,
        min_subgraph_size=5,
        num_rollouts=5,
    )

    fig, axes = plt.subplots(2, sample_count, figsize=(4 * sample_count, 7))
    if sample_count == 1:
        axes = np.array(axes).reshape(2, 1)
    plt.subplots_adjust(wspace=0.15, hspace=0.35)

    for i, idx in enumerate(indices):
        original_data = test_data[idx]
        data_t = transform(original_data.clone()).to(DEVICE)

        gt_nodes = get_ground_truth_nodes(data_t)
        k = min(len(gt_nodes), data_t.num_nodes)
        pred_nodes = set()
        jaccard = float("nan")

        if k > 0:
            try:
                target_class = int(data_t.y.item())
                node_scores, _ = explainer.explain(data_t, target_class=target_class)
                pred_nodes = set(np.argsort(node_scores)[-k:].tolist())
                union = len(gt_nodes | pred_nodes)
                jaccard = len(gt_nodes & pred_nodes) / union if union > 0 else 0.0
            except Exception as exc:
                print(f"SubGraphX explanation failed for graph {idx}: {exc}")

        graph_nx = to_networkx(data_t.cpu(), to_undirected=True)
        pos = nx.spring_layout(graph_nx, seed=42)

        ax = axes[0, i]
        gt_colors = ["#d62728" if node_id in gt_nodes else "#aec7e8" for node_id in range(data_t.num_nodes)]
        nx.draw(graph_nx, pos, ax=ax, with_labels=False, node_color=gt_colors, node_size=350, edge_color="#555555", width=1.2)
        ax.set_title(f"Graph {idx} - Ground Truth (k={k})")

        ax = axes[1, i]
        pred_colors = get_node_colors(data_t.num_nodes, gt_nodes, pred_nodes)
        nx.draw(graph_nx, pos, ax=ax, with_labels=False, node_color=pred_colors, node_size=350, edge_color="#555555", width=1.2)
        ax.set_title(f"Graph {idx} - SubGraphX (Jaccard={jaccard:.2f})")

    legend_elements = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markersize=12, label="Ground Truth / False Negative"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", markersize=12, label="True Positive (Correct)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#ff7f0e", markersize=12, label="False Positive (Wrong Prediction)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#aec7e8", markersize=12, label="True Negative (Background)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.02), frameon=True, fontsize=10, borderpad=1, edgecolor="gray")
    plt.tight_layout(rect=[0.05, 0.12, 1, 0.96])

    pdf_path = RESULTS_DIR / f"subgraphx_ba2motif_visual_seed_{seed}.pdf"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {pdf_path}")

def evaluate_subgraphx(model, test_data, transform):
    model.eval()
    jaccards = []
    aurocs = []
    
    explainer = SubGraphXExplainer(
        model=model, 
        num_classes=1, 
        max_steps=30, 
        min_subgraph_size=5, 
        num_rollouts=5
    )

    times_ms = []
    
    print("Evaluating SubGraphX explanations...")
    for data in test_data:
        data_t = transform(data.clone()).to(DEVICE)
        
        # Ground Truth Extraction Fix: Safely check for the native mask variable
        if hasattr(data_t, 'explanation_mask'):
            gt_mask = data_t.explanation_mask.squeeze().detach().cpu().numpy()
        elif hasattr(data_t, 'explaination_mask'):
            gt_mask = data_t.explaination_mask.squeeze().detach().cpu().numpy()
        elif hasattr(data_t, 'node_mask'):
            gt_mask = data_t.node_mask.squeeze().detach().cpu().numpy()
        else:
            raise AttributeError("Graph data object is missing 'explanation_mask' and 'node_mask'.")

        k = int(gt_mask.sum())
        if k == 0 or gt_mask.sum() == len(gt_mask):
            continue
            
        _sync_if_cuda()
        t0 = time.perf_counter()
        
        # Target the Ground Truth class to benchmark motif recovery across both classes
        target_class = int(data_t.y.item())
        node_scores, _ = explainer.explain(data_t, target_class=target_class)
        _sync_if_cuda()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        
        # Jaccard
        top_k = set(np.argsort(node_scores)[-k:].tolist())
        gt_set = set(np.where(gt_mask)[0].tolist())
        inter = len(gt_set & top_k)
        union = len(gt_set | top_k)
        jaccards.append(inter / union if union > 0 else 0.0)
        
        # AUROC
        try:
            aurocs.append(roc_auc_score(gt_mask, node_scores))
        except:
            pass

    arr = np.asarray(times_ms, dtype=float)
    timing = {
        "mean_ms": float(arr.mean()) if arr.size else float("nan"),
        "median_ms": float(np.median(arr)) if arr.size else float("nan"),
        "p90_ms": float(np.percentile(arr, 90)) if arr.size else float("nan"),
        "total_s": float(arr.sum() / 1000.0) if arr.size else float("nan"),
        "graphs_per_s": float(1000.0 / arr.mean()) if arr.size and arr.mean() > 0 else float("nan"),
        "n_graphs": int(arr.size),
    }

    jaccard_mean = float(np.mean(jaccards)) if jaccards else float("nan")
    auroc_mean = float(np.mean(aurocs)) if aurocs else float("nan")
    return jaccard_mean, auroc_mean, timing

def run_experiment(dataset_list, transform, seed, epochs, batch_size, lr, early_stop_patience, min_delta):
    print(f"--- BA2Motif SubGraphX (Vanilla GIN) | seed={seed} ---")
    set_seed(seed)
    
    train_data, val_data, test_data = split_train_val_test(dataset_list, seed=seed)
    train_loader = make_loader(train_data, transform, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(val_data, transform, batch_size=batch_size, shuffle=False)
    test_loader = make_loader(test_data, transform, batch_size=batch_size, shuffle=False)

    node_size = train_loader.dataset[0].x.shape[1]
    
    base_model = build_vanilla_model(node_size=node_size, aggr="sum")
    criterion = BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(base_model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6)

    best_state = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    _sync_if_cuda()
    train_start = time.perf_counter()
    
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(base_model, train_loader, criterion, optimizer)
        val_metrics = evaluate_loader(base_model, val_loader, criterion)
        scheduler.step(val_metrics["loss"])

        if (best_val_loss - val_metrics["loss"]) > min_delta:
            best_val_loss = val_metrics["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | train_acc={tr_acc:.4f} | val_acc={val_metrics['acc']:.4f}")

        if epochs_without_improvement >= early_stop_patience:
            print(f"Early stopping at epoch {epoch}")
            break

    _sync_if_cuda()
    train_time_s = time.perf_counter() - train_start

    if best_state is not None:
        base_model.load_state_dict(best_state)
    test_metrics = evaluate_loader(base_model, test_loader, criterion)

    base_model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(DEVICE)
            logits = base_model(batch.x, batch.edge_index, batch.batch)
            preds = (logits.view(-1) > 0).long()
            labels = batch.y.view(-1).long()
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

    all_preds_np = torch.cat(all_preds).numpy()
    all_labels_np = torch.cat(all_labels).numpy()
    test_f1 = f1_score(all_labels_np, all_preds_np, average="macro")
    test_process_total_s = benchmark_test_inference_total(base_model, test_loader)
    
    print(f"Vanilla GIN Test Acc: {test_metrics['acc']:.4f}")
    
    eval_model = EvalModelAdapter(base_model).to(DEVICE)
    
    # Evaluate on the entire test set
    jaccard, auroc, timing = evaluate_subgraphx(eval_model, test_data, transform)
    
    print(f"SubGraphX Jaccard: {jaccard:.4f}")
    print(f"SubGraphX AUROC:   {auroc:.4f}")
    print(f"Test F1:            {test_f1:.4f}")
    print(f"Train Time:         {train_time_s:.2f}s")
    print(f"Test Infer Time:    {test_process_total_s:.2f}s")
    print(f"SubGraphX Time:     {timing['total_s']:.2f}s ({timing['mean_ms']:.2f} ms/graph)")
    
    return {
        "experiment": "vanilla_gin_sum",
        "expl_method": "subgraphx",
        "seed": seed,
        "test_acc": float(test_metrics["acc"]),
        "test_f1": float(test_f1),
        "test_clf_auroc": float(test_metrics["clf_auroc"]),
        "test_jaccard": float(jaccard),
        "test_expl_auroc": float(auroc),
        "train_time_s": float(train_time_s),
        "test_process_total_s": float(test_process_total_s),
        "explain_total_s": float(timing["total_s"]),
        "mean_ms": float(timing["mean_ms"]),
        "median_ms": float(timing["median_ms"]),
        "p90_ms": float(timing["p90_ms"]),
        "graphs_per_s": float(timing["graphs_per_s"]),
        "n_graphs": int(timing["n_graphs"]),
    }, eval_model, test_data


def _fmt_mean_std(exp_df, metric):
    m = exp_df[metric].mean()
    s = exp_df[metric].std() if len(exp_df) > 1 else 0.0
    return f"{m:.2f}±{s:.2f}"

def main():
    print(f"Device: {DEVICE}")
    data_path = Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/data/Custom_BA2Motif/custom_ba2motif_dataset.pt")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {data_path}")

    dataset_list = torch.load(data_path, weights_only=False)
    for i, data in enumerate(dataset_list):
        data.y = torch.tensor([0]) if i < 500 else torch.tensor([1])
        data.x = torch.ones((data.num_nodes, 1))
        if not hasattr(data, "edge_attr"):
            data.edge_attr = None

    transform = functools.partial(get_one_hot_degree_clamped, max_degree=4)

    seeds = [0, 1, 2]
    all_results = []
    
    for seed in seeds:
        seed_start = time.perf_counter()
        res, eval_model, test_data = run_experiment(
            dataset_list=dataset_list, transform=transform, seed=seed,
            epochs=200, batch_size=64, lr=3e-4, early_stop_patience=25, min_delta=1e-4
        )
        res["end_to_end_s"] = float(time.perf_counter() - seed_start)
        all_results.append(res)
        plot_subgraphx_visualizations(seed=seed, test_data=test_data, transform=transform, model=eval_model)
        
    df = pl.DataFrame(all_results)
    print("\n--- Final SubGraphX BA2Motif Results (Vanilla GIN) ---")
    print(df)

    exp_df = df.filter(pl.col("experiment") == "vanilla_gin_sum")
    summary_df = pl.DataFrame([
        {
            "experiment": "vanilla_gin_sum",
            "expl_method": "subgraphx",
            "test_acc": _fmt_mean_std(exp_df, "test_acc"),
            "test_f1": _fmt_mean_std(exp_df, "test_f1"),
            "test_clf_auroc": _fmt_mean_std(exp_df, "test_clf_auroc"),
            "test_jaccard": _fmt_mean_std(exp_df, "test_jaccard"),
            "test_expl_auroc": _fmt_mean_std(exp_df, "test_expl_auroc"),
            "train_time_s": _fmt_mean_std(exp_df, "train_time_s"),
            "test_infer_s": _fmt_mean_std(exp_df, "test_process_total_s"),
            "explain_time_s": _fmt_mean_std(exp_df, "explain_total_s"),
            "explain_ms_graph": _fmt_mean_std(exp_df, "mean_ms"),
            "explain_median_ms": _fmt_mean_std(exp_df, "median_ms"),
            "explain_p90_ms": _fmt_mean_std(exp_df, "p90_ms"),
            "graphs_per_s": _fmt_mean_std(exp_df, "graphs_per_s"),
            "n_graphs": _fmt_mean_std(exp_df, "n_graphs"),
            "end_to_end_s": _fmt_mean_std(exp_df, "end_to_end_s"),
        }
    ])

    print("\nSummary Results:")
    print(summary_df)
    df.write_csv(RESULTS_DIR / "subgraphx_ba2motif_results.csv")
    summary_df.write_csv(RESULTS_DIR / "subgraphx_ba2motif_summary.csv")
    print("Saved results to CSV.")

if __name__ == "__main__":
    main()