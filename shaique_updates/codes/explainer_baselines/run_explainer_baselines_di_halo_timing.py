import sys
import os
import io
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import polars as pl
import networkx as nx
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from sklearn.metrics import f1_score

sys.path.append("/home/moso00002/bcosgnn/bcosgnn")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/agg_experiments")

from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau

from GINE_Di_Halo_agg import (
    build_vanilla_model, train_one_epoch, evaluate_loader,
    ZincProcessedDataset, split_train_val_test, make_loader, set_seed, EvalModelAdapter
)
from bcosgnn.evaluation import evaluate_auroc_edge, evaluate_jaccard_edge

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/explainer_baselines")
MODELS_DIR = BASE_DIR / "saved_models"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def _sync_if_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def get_input_x_edge_attributions(model, data):
    from bcosgnn.explain_edge_attr import input_x_gradient
    data = data.to(DEVICE)
    batch = torch.zeros(data.x.size(0), dtype=torch.long, device=DEVICE)
    attr = input_x_gradient(model, data.x, data.edge_index, data.edge_attr, batch, target=None)
    if attr["edge_attr"] is not None:
        edge_attr = attr["edge_attr"].sum(dim=-1).abs()
    else:
        node_attr = attr["x"].sum(dim=-1).abs()
        row, col = data.edge_index
        edge_attr = node_attr[row] + node_attr[col]
    return edge_attr.cpu()

def time_explain_per_graph_model(model, dataset, expl_method, warmup: int = 2, max_graphs=None):
    model.eval()
    times_ms = []
    graphs = dataset[:max_graphs] if max_graphs is not None else dataset
    eval_model = EvalModelAdapter(model).to(DEVICE)
    eval_model.eval()

    for data in graphs[:warmup]:
        if expl_method == "input_x_gradient":
            _ = get_input_x_edge_attributions(eval_model, data)

    for data in graphs:
        _sync_if_cuda()
        start = time.perf_counter()
        if expl_method == "input_x_gradient":
            _ = get_input_x_edge_attributions(eval_model, data)
        _sync_if_cuda()
        end = time.perf_counter()
        times_ms.append((end - start) * 1000.0)

    arr = np.asarray(times_ms, dtype=float)
    mean_ms = float(arr.mean()) if arr.size else float('nan')
    median_ms = float(np.median(arr)) if arr.size else float('nan')
    p90_ms = float(np.percentile(arr, 90)) if arr.size else float('nan')
    total_s = float(arr.sum() / 1000.0) if arr.size else float('nan')
    graphs_per_s = float(1000.0 / mean_ms) if mean_ms > 0 else float('nan')

    return {
        'mean_ms': mean_ms,
        'median_ms': median_ms,
        'p90_ms': p90_ms,
        'total_s': total_s,
        'graphs_per_s': graphs_per_s,
        'n_graphs': int(arr.size),
    }

def benchmark_test_inference_total(model, test_loader):
    model.eval()
    _sync_if_cuda()
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(DEVICE)
            _ = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    _sync_if_cuda()
    return time.perf_counter() - t0


def train_and_eval_model(experiment_name, build_model_fn, dataset, train_loader, val_loader, test_loader, test_data,
                         seed, epochs, lr, early_stop_patience, min_delta, num_classes, do_expl_metrics, expl_method):
    print(f"--- Training {experiment_name} (Seed {seed}) ---")
    model = build_model_fn()
    criterion = CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6)
    
    best_state = None
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    checkpoint_path = MODELS_DIR / f"best_{experiment_name}_seed_{seed}_timing.pt"
    
    _sync_if_cuda()
    train_start = time.perf_counter()
    
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_metrics = evaluate_loader(model, val_loader, criterion, num_classes=num_classes)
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
            
    _sync_if_cuda()
    train_time_s = time.perf_counter() - train_start
            
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif best_state is not None:
        model.load_state_dict(best_state)
        
    eval_model = EvalModelAdapter(model).to(DEVICE)
    test_metrics = evaluate_loader(model, test_loader, criterion, num_classes=num_classes)
    
    # Calculate F1 score manually
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(DEVICE)
            logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(batch.y.cpu())
            
    all_preds_np = torch.cat(all_preds).numpy()
    all_labels_np = torch.cat(all_labels).numpy()
    test_f1 = f1_score(all_labels_np, all_preds_np, average='macro')
    
    test_process_total_s = benchmark_test_inference_total(model, test_loader)
    
    if do_expl_metrics:
        timing = time_explain_per_graph_model(model, test_data, expl_method)
        test_jaccard = float(evaluate_jaccard_edge(eval_model, test_data, method=expl_method))
        test_expl_auroc = float(evaluate_auroc_edge(eval_model, test_data, method=expl_method))
    else:
        test_jaccard = float("nan")
        test_expl_auroc = float("nan")
        timing = {'mean_ms': float("nan"), 'median_ms': float("nan"), 'p90_ms': float("nan"), 'total_s': float("nan"), 'graphs_per_s': float("nan"), 'n_graphs': 0}
        
    print("\n--- Final Test Metrics ---")
    print(f"Experiment : {experiment_name}")
    print(f"Test Acc   : {test_metrics['acc']:.4f}")
    print(f"Test F1    : {test_f1:.4f}")
    print(f"Test AUROC : {test_metrics['clf_auroc']:.4f}")
    print(f"Explainer  : {expl_method}")
    print(f"Jaccard    : {test_jaccard:.4f}")
    print(f"Expl AUROC : {test_expl_auroc:.4f}")
    print(f"Train Time : {train_time_s:.2f}s")
    print(f"Test Infer : {test_process_total_s:.2f}s")
    print(f"Expl Time  : {timing['total_s']:.2f}s ({timing['mean_ms']:.2f} ms/graph)")
    print("--------------------------\n")
    
    return {
        "experiment": experiment_name,
        "expl_method": expl_method,
        "seed": seed,
        "test_acc": float(test_metrics["acc"]),
        "test_f1": test_f1,
        "test_clf_auroc": float(test_metrics["clf_auroc"]),
        "test_jaccard": test_jaccard,
        "test_expl_auroc": test_expl_auroc,
        "train_time_s": train_time_s,
        "test_process_total_s": test_process_total_s,
        "explain_total_s": timing['total_s'],
        "mean_ms": timing['mean_ms'],
        "median_ms": timing['median_ms'],
        "p90_ms": timing['p90_ms'],
        "graphs_per_s": timing['graphs_per_s'],
        "n_graphs": timing['n_graphs'],
    }, model

def main():
    dataset_path = Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/multi_class_Zinc/zinc_di_halo_benzene_data")
    dataset = ZincProcessedDataset(root=str(dataset_path))
    
    node_size = dataset.num_node_features
    edge_size = dataset.num_edge_features
    num_classes = dataset.num_classes
    
    seeds = [0, 1, 2]
    epochs = 200
    batch_size = 64
    lr = 1e-3
    hidden_dim = 128
    early_stop_patience = 25
    min_delta = 1e-4
    
    all_results = []
    
    for seed in seeds:
        print("=" * 60)
        print(f"SEED {seed}")
        print("=" * 60)
        set_seed(seed)
        
        train_idx, val_idx, test_idx = split_train_val_test(dataset, seed=seed)
        train_loader = make_loader(train_idx, dataset, batch_size=batch_size, shuffle=True)
        val_loader = make_loader(val_idx, dataset, batch_size=batch_size, shuffle=False)
        test_loader = make_loader(test_idx, dataset, batch_size=batch_size, shuffle=False)
        test_data = [dataset[int(i)] for i in test_idx]
        
        seed_start = time.perf_counter()
        # Train Vanilla GINE (SUM)
        def build_van():
            return build_vanilla_model(node_size, edge_size, hidden_dim, num_classes, aggr="sum")
        
        van_res, van_model = train_and_eval_model("vanilla_gine_sum", build_van, dataset, train_loader, val_loader, test_loader, test_data,
                                                  seed, epochs, lr, early_stop_patience, min_delta, num_classes, do_expl_metrics=True, expl_method="input_x_gradient")
        
        van_res["end_to_end_s"] = time.perf_counter() - seed_start
        all_results.append(van_res)
        
    df = pl.DataFrame(all_results)
    print("\nAll Results:")
    print(df)
    
    # Calculate Summary
    summary_rows = []
    for exp in ["vanilla_gine_sum"]:
        exp_df = df.filter(pl.col("experiment") == exp)
        def fmt(metric):
            m = exp_df[metric].mean()
            s = exp_df[metric].std() if len(exp_df) > 1 else 0.0
            return f"{m:.2f}±{s:.2f}"
            
        summary_rows.append({
            "experiment": exp,
            "test_acc": fmt("test_acc"),
            "test_f1": fmt("test_f1"),
            "test_jaccard": fmt("test_jaccard"),
            "test_expl_auroc": fmt("test_expl_auroc"),
            "train_time_s": fmt("train_time_s"),
            "test_infer_s": fmt("test_process_total_s"),
            "explain_time_s": fmt("explain_total_s"),
            "explain_ms_graph": fmt("mean_ms"),
            "end_to_end_s": fmt("end_to_end_s"),
        })
        
    summary_df = pl.DataFrame(summary_rows)
    print("\nSummary Results:")
    print(summary_df)
    
    df.write_csv(RESULTS_DIR / "di_halo_timing_results.csv")
    summary_df.write_csv(RESULTS_DIR / "di_halo_timing_summary.csv")
    print("Saved CSV results.")
    
if __name__ == "__main__":
    main()
