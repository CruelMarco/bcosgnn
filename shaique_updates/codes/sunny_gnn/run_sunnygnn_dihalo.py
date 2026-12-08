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

import random
from pathlib import Path
import torch
import numpy as np
import polars as pl
from torch_geometric.data import Batch, InMemoryDataset
from torch_geometric.loader import DataLoader

sys.path.append("/home/moso00002/bcosgnn/bcosgnn")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/agg_experiments")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/scratch/SUNNY-GNN")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/sunny_gnn")

from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

# Import SunnyGNN components
import dgl
from models.sunnygnn import SunnyGNN, ExtractorMLP
from models.gine import GINE
from pyg_to_dgl import convert_pyg_to_dgl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUNTIME_DEVICE = DEVICE
BASE_DIR = Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/sunny_gnn")
MODELS_DIR = BASE_DIR / "saved_models"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Dataset ──────────────────────────────────────────────────────────────────

class ZincProcessedDataset(InMemoryDataset):
    def __init__(self, root, transform=None, pre_transform=None):
        super().__init__(root, transform, pre_transform)
        data_path = Path(self.processed_dir) / "data.pt"
        print(f"Loading data from: {data_path.resolve()}")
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


# ── Utilities ────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_train_val_test(dataset, seed: int, test_size: float = 0.1, val_size: float = 0.1):
    labels = np.array([int(dataset[i].y.item()) for i in range(len(dataset))])
    indices = np.arange(len(dataset))

    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=labels,
    )
    train_val_labels = labels[train_val_idx]
    val_ratio_on_trainval = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_ratio_on_trainval, random_state=seed, stratify=train_val_labels,
    )
    return train_idx, val_idx, test_idx


def make_loader(indices, dataset, batch_size: int = 64, shuffle: bool = False):
    subset = dataset.index_select(torch.tensor(indices, dtype=torch.long))
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle)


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


# ── Training ─────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, epoch, gamma=0.01, use_sunny_objective=True):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_graphs = 0

    for batch_idx, batch in enumerate(loader, start=1):
        optimizer.zero_grad()

        # Convert to DGL
        dgl_batch = _move_graph_to_runtime_device(convert_pyg_to_dgl(batch))

        # Extract one label per graph
        graph_labels = []
        for g in dgl.unbatch(dgl_batch):
            graph_labels.append(g.ndata['y'][0].item())
        graph_labels = torch.tensor(graph_labels, dtype=torch.long, device=RUNTIME_DEVICE)

        if use_sunny_objective:
            enc_logits, pred_loss, cts_loss = model(
                dgl_batch, labels=graph_labels, training=True, epoch=epoch,
            )
            loss = pred_loss + gamma * cts_loss
        else:
            enc_logits = model(dgl_batch, labels=None, training=False)
            loss = torch.nn.functional.cross_entropy(enc_logits, graph_labels)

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


# ── Evaluation ───────────────────────────────────────────────────────────────

@torch.inference_mode()
def evaluate_loader(model, loader, num_classes):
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

        all_logits.append(enc_logits.detach().cpu())
        all_labels.append(graph_labels.detach().cpu())

    logits_all = torch.cat(all_logits)
    labels_all = torch.cat(all_labels).numpy()
    predictions_all = logits_all.argmax(dim=-1).numpy()
    probs = torch.softmax(logits_all, dim=-1).numpy()
    try:
        clf_auroc = float(
            roc_auc_score(labels_all, probs, multi_class="ovr", labels=np.arange(num_classes))
        )
    except ValueError:
        clf_auroc = float("nan")

    return {
        "loss": total_loss / total_graphs,
        "acc": total_correct / total_graphs,
        "balanced_acc": float(balanced_accuracy_score(labels_all, predictions_all)),
        "macro_f1": float(f1_score(labels_all, predictions_all, average="macro", zero_division=0)),
        "predicted_class_counts": np.bincount(predictions_all, minlength=num_classes).tolist(),
        "clf_auroc": clf_auroc,
    }


# ── Explanation evaluation ───────────────────────────────────────────────────

def _get_gt_node_mask(data, gt_attr="explanation_mask"):
    value = getattr(data, gt_attr, None)
    if value is not None:
        return value.detach().cpu().view(-1).numpy().astype(int)
    return None


def _derive_edge_mask(data, gt_attr="explanation_mask"):
    """Derives a GT edge mask from a GT node mask: edge in motif if BOTH endpoints in motif."""
    gt = getattr(data, gt_attr, None)
    if gt is None:
        return None
    node_mask = gt.squeeze().detach().cpu().numpy().astype(int)
    src, dst = data.edge_index.detach().cpu().numpy()
    edge_mask = (node_mask[src] == 1) & (node_mask[dst] == 1)
    return edge_mask.astype(int)


@torch.inference_mode()
def _sunnygnn_edge_scores(model, data):
    """Get per-edge attention scores from SUNNY-GNN explain mode."""
    single_batch = Batch.from_data_list([data])
    dgl_graph = _move_graph_to_runtime_device(convert_pyg_to_dgl(single_batch))

    edge_logits = model(dgl_graph, explain=True)
    if edge_logits.dim() > 1:
        edge_logits = edge_logits.squeeze(-1)
    edge_scores = torch.sigmoid(edge_logits).detach().cpu().numpy().reshape(-1)
    return edge_scores


@torch.inference_mode()
def _sunnygnn_node_scores_from_edge_attention(model, data):
    """Aggregate edge attention scores to node scores via max."""
    edge_scores = _sunnygnn_edge_scores(model, data)

    edge_index = data.edge_index.detach().cpu().numpy()
    src = edge_index[0]
    dst = edge_index[1]

    node_scores = np.zeros(int(data.num_nodes), dtype=np.float32)
    if edge_scores.size > 0:
        np.maximum.at(node_scores, src, edge_scores)
        np.maximum.at(node_scores, dst, edge_scores)
    return node_scores


@torch.inference_mode()
def evaluate_explanations_sunnygnn(model, test_data):
    """Evaluate node-level and edge-level explanation metrics."""
    model.eval()
    node_jaccard_scores = []
    node_auroc_scores = []
    edge_jaccard_scores = []
    edge_auroc_scores = []

    for data in test_data:
        data_t = data.clone()

        # ── Node-level metrics ──
        gt_node_mask = _get_gt_node_mask(data_t)
        if gt_node_mask is not None:
            k = int(gt_node_mask.sum())
            if k > 0:
                try:
                    node_scores = _sunnygnn_node_scores_from_edge_attention(model, data_t)
                    top_k = set(np.argsort(node_scores)[-k:].tolist())
                    gt_set = set(np.where(gt_node_mask == 1)[0].tolist())
                    inter = len(gt_set & top_k)
                    union = len(gt_set | top_k)
                    node_jaccard_scores.append(inter / union if union > 0 else 0.0)

                    if gt_node_mask.sum() > 0 and gt_node_mask.sum() < len(gt_node_mask):
                        node_auroc_scores.append(float(roc_auc_score(gt_node_mask, node_scores)))
                except Exception:
                    node_jaccard_scores.append(0.0)

        # ── Edge-level metrics ──
        gt_edge_mask = _derive_edge_mask(data_t)
        if gt_edge_mask is not None:
            k_e = int(gt_edge_mask.sum())
            if k_e > 0:
                try:
                    edge_scores = _sunnygnn_edge_scores(model, data_t)
                    top_k_e = set(np.argsort(edge_scores)[-k_e:].tolist())
                    gt_set_e = set(np.where(gt_edge_mask == 1)[0].tolist())
                    inter_e = len(gt_set_e & top_k_e)
                    union_e = len(gt_set_e | top_k_e)
                    edge_jaccard_scores.append(inter_e / union_e if union_e > 0 else 0.0)

                    if gt_edge_mask.sum() > 0 and gt_edge_mask.sum() < len(gt_edge_mask):
                        edge_auroc_scores.append(float(roc_auc_score(gt_edge_mask, edge_scores)))
                except Exception:
                    edge_jaccard_scores.append(0.0)

    return {
        "test_jaccard": float(np.mean(node_jaccard_scores)) if node_jaccard_scores else float("nan"),
        "test_expl_auroc": float(np.mean(node_auroc_scores)) if node_auroc_scores else float("nan"),
        "test_edge_jaccard": float(np.mean(edge_jaccard_scores)) if edge_jaccard_scores else float("nan"),
        "test_expl_edge_auroc": float(np.mean(edge_auroc_scores)) if edge_auroc_scores else float("nan"),
    }


# ── Full train-and-eval pipeline ────────────────────────────────────────────

def train_and_eval_sunnygnn(experiment_name, build_model_fn, dataset, train_idx, val_idx, test_idx,
                             num_classes, seed, epochs, batch_size, lr, early_stop_patience,
                             min_delta, warmup_epochs):
    train_loader = make_loader(train_idx, dataset, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(val_idx, dataset, batch_size=batch_size, shuffle=False)
    test_loader = make_loader(test_idx, dataset, batch_size=batch_size, shuffle=False)
    test_data = [dataset[int(i)] for i in test_idx]

    _resolve_runtime_device()
    model = build_model_fn().to(RUNTIME_DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-5)

    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    checkpoint_path = MODELS_DIR / f"best_{experiment_name}_seed_{seed}.pt"
    best_state = None

    for epoch in range(1, epochs + 1):
        use_sunny_objective = epoch > warmup_epochs
        tr_loss, tr_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            epoch,
            use_sunny_objective=use_sunny_objective,
        )
        val_metrics = evaluate_loader(model, val_loader, num_classes)
        scheduler.step(val_metrics["loss"])

        if epoch % 10 == 0 or epoch == 1:
            phase = "sunny" if use_sunny_objective else "warmup"
            print(f"Epoch {epoch:03d} [{phase}] | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                  f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
                  f"val_bal_acc={val_metrics['balanced_acc']:.4f} "
                  f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}")
            print(f"  val predicted-class counts: {val_metrics['predicted_class_counts']}")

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

    test_metrics = evaluate_loader(model, test_loader, num_classes)
    expl_metrics = evaluate_explanations_sunnygnn(model, test_data)

    print("\n--- Final Test Metrics ---")
    print(f"Experiment          : {experiment_name}")
    print(f"Test Acc            : {test_metrics['acc']:.4f}")
    print(f"Test Balanced Acc   : {test_metrics['balanced_acc']:.4f}")
    print(f"Test Macro F1       : {test_metrics['macro_f1']:.4f}")
    print(f"Test AUROC          : {test_metrics['clf_auroc']:.4f}")
    print(f"Test class counts   : {test_metrics['predicted_class_counts']}")
    print(f"Test Jaccard (node) : {expl_metrics['test_jaccard']:.4f}")
    print(f"Test AUROC (node)   : {expl_metrics['test_expl_auroc']:.4f}")
    print(f"Test Jaccard (edge) : {expl_metrics['test_edge_jaccard']:.4f}")
    print(f"Test AUROC (edge)   : {expl_metrics['test_expl_edge_auroc']:.4f}")
    print("--------------------------\n")

    return {
        "experiment": experiment_name,
        "seed": seed,
        "test_acc": float(test_metrics["acc"]),
        "test_balanced_acc": float(test_metrics["balanced_acc"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "test_clf_auroc": float(test_metrics["clf_auroc"]),
        "test_jaccard": expl_metrics["test_jaccard"],
        "test_expl_auroc": expl_metrics["test_expl_auroc"],
        "test_edge_jaccard": expl_metrics["test_edge_jaccard"],
        "test_expl_edge_auroc": expl_metrics["test_expl_edge_auroc"],
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    # Load dataset
    candidate_paths = [
        Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/multi_class_Zinc/zinc_di_halo_benzene_data"),
    ]
    dataset_path = next((p for p in candidate_paths if p.exists()), None)
    if dataset_path is None:
        raise FileNotFoundError("Cannot find zinc_di_halo_benzene_data.")

    dataset = ZincProcessedDataset(root=str(dataset_path))
    node_size = dataset.num_node_features
    edge_size = dataset.num_edge_features
    num_classes = dataset.num_classes
    print(f"Dataset size: {len(dataset)}")
    print(f"Node features: {node_size}")
    print(f"Edge features: {edge_size}")
    print(f"Classes: {num_classes}")

    seeds = [0, 1, 2]
    epochs = 200
    batch_size = 64
    lr = 1e-3
    hidden_dim = 128
    early_stop_patience = 25
    min_delta = 1e-4
    warmup_epochs = 10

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

        train_idx, val_idx, test_idx = split_train_val_test(dataset, seed=seed)

        for pool_type in ["sum", "mean", "max"]:
            experiment_name = f"sunnygnn_gine_{pool_type}"
            print(f"Starting experiment: {experiment_name}", flush=True)

            def build_model(pool_type=pool_type):
                encoder = GINE(
                    in_dim=node_size, edge_dim=edge_size, hidden_dim=hidden_dim,
                    num_convs=3, aggr="sum", pool_type=pool_type,
                )
                extractor = ExtractorMLP(in_dim=32 * 3)
                model = SunnyGNN(
                    pret_encoder=None, encoder=encoder, extractor=extractor, in_dim=node_size,
                )
                model.set_config(config)
                model.proj_head = torch.nn.Sequential(
                    torch.nn.Linear(hidden_dim, 32, bias=False),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.5),
                )
                # Output layer for num_classes
                model.encoder.readout = torch.nn.Sequential(
                    torch.nn.Linear(hidden_dim, hidden_dim),
                    torch.nn.ReLU(),
                    torch.nn.Linear(hidden_dim, hidden_dim),
                    torch.nn.ReLU(),
                    torch.nn.Linear(hidden_dim, num_classes),
                )
                return model.to(RUNTIME_DEVICE)

            res = train_and_eval_sunnygnn(
                experiment_name, build_model, dataset, train_idx, val_idx, test_idx,
                num_classes, seed, epochs, batch_size, lr, early_stop_patience, min_delta, warmup_epochs,
            )
            all_results.append(res)

    # ── Save per-seed CSV ──
    df = pl.DataFrame(all_results)
    print("\nAll Results:")
    print(df)
    df.write_csv(RESULTS_DIR / "dihalo_sunnygnn_results.csv")
    print("Saved per-seed CSV results.")

    # ── Compute mean ± std across seeds, grouped by experiment (agg type) ──
    metrics_keys = [
        "test_acc", "test_balanced_acc", "test_macro_f1", "test_clf_auroc",
        "test_jaccard", "test_expl_auroc",
        "test_edge_jaccard", "test_expl_edge_auroc",
    ]

    def _fmt(values):
        m = float(np.nanmean(values))
        s = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
        return f"{m:.4f}\u00b1{s:.4f}"

    summary_rows = []
    for experiment_name in df["experiment"].unique(maintain_order=True):
        exp_df = df.filter(pl.col("experiment") == experiment_name)
        row = {"experiment": experiment_name}
        for key in metrics_keys:
            values = exp_df[key].to_numpy().astype(float)
            row[key] = _fmt(values)
        summary_rows.append(row)

    df_summary = pl.DataFrame(summary_rows)
    summary_csv = RESULTS_DIR / "dihalo_sunnygnn_summary_mean_std.csv"
    df_summary.write_csv(summary_csv)

    print("\nMean \u00b1 std across seeds:")
    print(df_summary)
    print(f"Saved summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
