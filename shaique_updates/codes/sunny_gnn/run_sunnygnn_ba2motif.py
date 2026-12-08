import sys
import types
import os

os.environ.setdefault("DGL_DISABLE_GRAPHBOLT", "1")


def _stub_dgl_graphbolt():
    if 'dgl.graphbolt' not in sys.modules:
        graphbolt_stub = types.ModuleType('dgl.graphbolt')
        graphbolt_stub.__all__ = []
        sys.modules['dgl.graphbolt'] = graphbolt_stub


_stub_dgl_graphbolt()


def _ensure_torchdata_compat():
    class _IterDataPipe:
        pass

    class _Mapper(_IterDataPipe):
        def __init__(self, datapipe=None, fn=None, *args, **kwargs):
            self.datapipe = datapipe
            self.fn = fn

        def __iter__(self):
            if self.datapipe is None:
                return iter(())
            if self.fn is None:
                return iter(self.datapipe)
            return (self.fn(item) for item in self.datapipe)

    class _IterableWrapper(_IterDataPipe):
        def __init__(self, iterable=None, *args, **kwargs):
            self.iterable = [] if iterable is None else iterable

        def __iter__(self):
            return iter(self.iterable)

    torchdata_mod = sys.modules.get('torchdata')
    if torchdata_mod is None:
        torchdata_mod = types.ModuleType('torchdata')
        sys.modules['torchdata'] = torchdata_mod

    datapipes_mod = sys.modules.get('torchdata.datapipes')
    if datapipes_mod is None:
        datapipes_mod = types.ModuleType('torchdata.datapipes')
        sys.modules['torchdata.datapipes'] = datapipes_mod

    iter_mod = sys.modules.get('torchdata.datapipes.iter')
    if iter_mod is None:
        iter_mod = types.ModuleType('torchdata.datapipes.iter')
        sys.modules['torchdata.datapipes.iter'] = iter_mod

    if not hasattr(iter_mod, 'IterDataPipe'):
        iter_mod.IterDataPipe = _IterDataPipe
    if not hasattr(iter_mod, 'Mapper'):
        iter_mod.Mapper = _Mapper
    if not hasattr(iter_mod, 'IterableWrapper'):
        iter_mod.IterableWrapper = _IterableWrapper

    datapipes_mod.iter = iter_mod
    torchdata_mod.datapipes = datapipes_mod

    dataloader2_mod = sys.modules.get('torchdata.dataloader2')
    if dataloader2_mod is None:
        dataloader2_mod = types.ModuleType('torchdata.dataloader2')
        sys.modules['torchdata.dataloader2'] = dataloader2_mod

    graph_mod = sys.modules.get('torchdata.dataloader2.graph')
    if graph_mod is None:
        graph_mod = types.ModuleType('torchdata.dataloader2.graph')
        sys.modules['torchdata.dataloader2.graph'] = graph_mod

    dataloader2_mod.graph = graph_mod
    torchdata_mod.dataloader2 = dataloader2_mod


try:
    import torchdata.datapipes.iter as _torchdata_iter
    if not all(hasattr(_torchdata_iter, name) for name in ('IterDataPipe', 'Mapper', 'IterableWrapper')):
        _ensure_torchdata_compat()
except ImportError:
    _ensure_torchdata_compat()

import functools
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm
from torch_geometric.data import Batch

sys.path.append("/home/moso00002/bcosgnn/bcosgnn")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/agg_experiments")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/scratch/SUNNY-GNN")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/sunny_gnn")

from torch.nn import BCEWithLogitsLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score

from GIN_BA2Motif_agg import split_train_val_test, make_loader, set_seed, get_one_hot_degree_clamped

# Import SunnyGNN components
import dgl
from models.sunnygnn import SunnyGNN, ExtractorMLP
from models.gin import GIN
from pyg_to_dgl import convert_pyg_to_dgl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUNTIME_DEVICE = DEVICE
BASE_DIR = Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/sunny_gnn")
MODELS_DIR = BASE_DIR / "saved_models"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_runtime_device():
    global RUNTIME_DEVICE
    if RUNTIME_DEVICE.type != "cuda":
        return RUNTIME_DEVICE
    try:
        dgl.graph(([], []), num_nodes=1).to(RUNTIME_DEVICE)
    except Exception as error:
        print(f"CUDA detected but DGL CUDA backend unavailable ({error}). Falling back to CPU.")
        RUNTIME_DEVICE = torch.device("cpu")
    return RUNTIME_DEVICE


def _move_graph_to_runtime_device(graph):
    global RUNTIME_DEVICE
    try:
        return graph.to(RUNTIME_DEVICE)
    except Exception as error:
        if RUNTIME_DEVICE.type == "cuda":
            print(f"Failed moving DGL graph to CUDA ({error}). Falling back to CPU.")
            RUNTIME_DEVICE = torch.device("cpu")
            return graph.to(RUNTIME_DEVICE)
        raise

def train_one_epoch(model, loader, optimizer, gamma=0.01):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_graphs = 0

    for batch_idx, batch in enumerate(loader, start=1):
        optimizer.zero_grad()
        
        # Convert to DGL
        dgl_batch = _move_graph_to_runtime_device(convert_pyg_to_dgl(batch))
        labels = dgl_batch.ndata['y']
        
        # Since SunnyGNN batches graphs, we just take one label per graph
        graph_labels = []
        for g in dgl.unbatch(dgl_batch):
             graph_labels.append(g.ndata['y'][0].item())
        graph_labels = torch.tensor(graph_labels, dtype=torch.long, device=RUNTIME_DEVICE)

        # Forward pass
        enc_logits, pred_loss, cts_loss = model(dgl_batch, labels=graph_labels, training=True, epoch=0)
        
        loss = pred_loss + gamma * cts_loss
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()

        pred = enc_logits.argmax(dim=-1)
        total_loss += float(loss.item()) * batch.num_graphs
        total_correct += int((pred == graph_labels).sum().item())
        total_graphs += int(batch.num_graphs)

        if batch_idx == 1 or batch_idx % 20 == 0:
            print(f"  train batch {batch_idx:04d} | loss={loss.item():.4f}", flush=True)

    return total_loss / total_graphs, total_correct / total_graphs

@torch.inference_mode()
def evaluate_loader(model, loader):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_graphs = 0
    all_logits = []
    all_labels = []

    for batch in loader:
        dgl_batch = _move_graph_to_runtime_device(convert_pyg_to_dgl(batch))
        
        graph_labels = []
        for g in dgl.unbatch(dgl_batch):
             graph_labels.append(g.ndata['y'][0].item())
        graph_labels = torch.tensor(graph_labels, dtype=torch.long, device=RUNTIME_DEVICE)

        enc_logits = model(dgl_batch, labels=None, training=False)
        loss = torch.nn.functional.cross_entropy(enc_logits, graph_labels)
        
        pred = enc_logits.argmax(dim=-1)

        total_loss += float(loss.item()) * batch.num_graphs
        total_correct += int((pred == graph_labels).sum().item())
        total_graphs += int(batch.num_graphs)

        # SunnyGNN produces 2-class logits typically. Get prob for class 1
        probs = torch.softmax(enc_logits, dim=-1)[:, 1]
        all_logits.append(probs.detach().cpu())
        all_labels.append(graph_labels.detach().cpu())

    probs_all = torch.cat(all_logits).numpy()
    labels_all = torch.cat(all_labels).numpy()
    try:
        clf_auroc = float(roc_auc_score(labels_all, probs_all))
    except ValueError:
        clf_auroc = float("nan")

    return {
        "loss": total_loss / total_graphs,
        "acc": total_correct / total_graphs,
        "clf_auroc": clf_auroc,
    }


def _get_gt_node_mask(data):
    for attr in ("explanation_mask", "node_mask"):
        value = getattr(data, attr, None)
        if value is not None:
            return value.detach().cpu().view(-1).numpy().astype(int)
    return None


@torch.inference_mode()
def _sunnygnn_node_scores_from_edge_attention(model, data):
    single_batch = Batch.from_data_list([data])
    dgl_graph = _move_graph_to_runtime_device(convert_pyg_to_dgl(single_batch))

    edge_logits = model(dgl_graph, explain=True)
    if edge_logits.dim() > 1:
        edge_logits = edge_logits.squeeze(-1)
    edge_scores = torch.sigmoid(edge_logits).detach().cpu().numpy().reshape(-1)

    edge_index = data.edge_index.detach().cpu().numpy()
    src = edge_index[0]
    dst = edge_index[1]

    node_scores = np.zeros(int(data.num_nodes), dtype=np.float32)
    if edge_scores.size > 0:
        np.maximum.at(node_scores, src, edge_scores)
        np.maximum.at(node_scores, dst, edge_scores)
    return node_scores


@torch.inference_mode()
def evaluate_explanations_sunnygnn(model, dataset, transform=None):
    model.eval()
    jaccard_scores = []
    auroc_scores = []

    for data in dataset:
        data_t = transform(data.clone()) if transform else data.clone()
        gt_mask = _get_gt_node_mask(data_t)
        if gt_mask is None:
            continue

        k = int(gt_mask.sum())
        if k == 0:
            continue

        try:
            scores = _sunnygnn_node_scores_from_edge_attention(model, data_t)

            top_k = set(np.argsort(scores)[-k:].tolist())
            gt_set = set(np.where(gt_mask == 1)[0].tolist())
            inter = len(gt_set & top_k)
            union = len(gt_set | top_k)
            jaccard_scores.append(inter / union if union > 0 else 0.0)

            if gt_mask.sum() > 0 and gt_mask.sum() < len(gt_mask):
                auroc_scores.append(float(roc_auc_score(gt_mask, scores)))
        except Exception:
            jaccard_scores.append(0.0)

    mean_jaccard = float(np.mean(jaccard_scores)) if jaccard_scores else float("nan")
    mean_auroc = float(np.mean(auroc_scores)) if auroc_scores else float("nan")
    return mean_jaccard, mean_auroc


def train_and_eval_sunnygnn(experiment_name, build_model_fn, dataset_list, transform, seed, epochs, batch_size, lr, early_stop_patience, min_delta):
    train_data, val_data, test_data = split_train_val_test(dataset_list, seed=seed)
    train_loader = make_loader(train_data, transform, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(val_data, transform, batch_size=batch_size, shuffle=False)
    test_loader = make_loader(test_data, transform, batch_size=batch_size, shuffle=False)

    _resolve_runtime_device()
    model = build_model_fn().to(RUNTIME_DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-5)

    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    checkpoint_path = MODELS_DIR / f"best_{experiment_name}_seed_{seed}.pt"
    best_state = None
    
    import dgl
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer)
        val_metrics = evaluate_loader(model, val_loader)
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
        checkpoint = torch.load(checkpoint_path, map_location=RUNTIME_DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif best_state is not None:
        model.load_state_dict(best_state)
        
    test_metrics = evaluate_loader(model, test_loader)
    test_jaccard, test_expl_auroc = evaluate_explanations_sunnygnn(model, test_data, transform=transform)
        
    print("\n--- Final Test Metrics ---")
    print(f"Experiment : {experiment_name}")
    print(f"Test Acc   : {test_metrics['acc']:.4f}")
    print(f"Test AUROC : {test_metrics['clf_auroc']:.4f}")
    print(f"Test Jaccard (explain): {test_jaccard:.4f}")
    print(f"Test AUROC (explain)  : {test_expl_auroc:.4f}")
    print("--------------------------\n")
    
    return {
        "experiment": experiment_name,
        "seed": seed,
        "test_acc": float(test_metrics["acc"]),
        "test_clf_auroc": float(test_metrics["clf_auroc"]),
        "test_jaccard": test_jaccard,
        "test_expl_auroc": test_expl_auroc,
    }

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
    
    # SUNNY-GNN Configuration
    config = {
        'max_topk': 0.9,
        'min_topk': 0.1,
        'max_epoch': epochs,
        'n_pos': 3,
        'n_neg': 3,
        'k': 1,
        'temp': 1.0,
        'tau': 0.5
    }

    all_results = []
    _resolve_runtime_device()
    print(f"Using runtime device: {RUNTIME_DEVICE}", flush=True)
    
    for seed in seeds:
        print("=" * 60, flush=True)
        print(f"SEED {seed}", flush=True)
        print("=" * 60, flush=True)
        set_seed(seed)
        
        for pool_type in ["sum", "mean", "max"]:
            experiment_name = f"sunnygnn_gin_{pool_type}"
            print(f"Starting experiment: {experiment_name}", flush=True)
            
            def build_model():
                encoder = GIN(in_dim=node_size, hidden_dim=64, num_convs=3, aggr="sum", pool_type=pool_type)
                extractor = ExtractorMLP(in_dim=32 * 3)
                model = SunnyGNN(pret_encoder=None, encoder=encoder, extractor=extractor, in_dim=node_size)
                model.set_config(config)
                model.proj_head = torch.nn.Sequential(
                    torch.nn.Linear(64, 32, bias=False),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.5),
                )
                # Output layer for 2 classes in readout
                model.encoder.readout = torch.nn.Sequential(
                    torch.nn.Linear(64, 64),
                    torch.nn.ReLU(),
                    torch.nn.Linear(64, 64),
                    torch.nn.ReLU(),
                    torch.nn.Linear(64, 2)
                )
                return model.to(RUNTIME_DEVICE)
                
            res = train_and_eval_sunnygnn(experiment_name, build_model, dataset_list, transform,
                                          seed, epochs, batch_size, lr, early_stop_patience, min_delta)
            
            all_results.append(res)
            
    df = pl.DataFrame(all_results)

    
    print("\nAll Results:")
    print(df)
    df.write_csv(RESULTS_DIR / "ba2motif_sunnygnn_results.csv")
    print("Saved per-seed CSV results.")

    # ── Compute mean ± std across seeds, grouped by experiment (agg type) ──
    metrics_keys = ["test_acc", "test_clf_auroc", "test_jaccard", "test_expl_auroc"]

    summary_rows = []
    for experiment_name in df["experiment"].unique(maintain_order=True):
        exp_df = df.filter(pl.col("experiment") == experiment_name)
        row = {"experiment": experiment_name}
        for key in metrics_keys:
            values = exp_df[key].to_numpy().astype(float)
            row[f"{key}_mean"] = float(np.nanmean(values))
            row[f"{key}_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
        summary_rows.append(row)

    df_summary = pl.DataFrame(summary_rows)
    summary_csv = RESULTS_DIR / "ba2motif_sunnygnn_summary_mean_std.csv"
    df_summary.write_csv(summary_csv)

    print("\nMean ± std across seeds:")
    print(df_summary)
    print(f"Saved summary CSV: {summary_csv}")

if __name__ == "__main__":
    main()
