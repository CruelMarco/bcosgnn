import sys
import os
import copy
import random
import time
from pathlib import Path
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from torch_geometric.data import DataLoader
from torch_geometric.nn import MessagePassing, GINEConv, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.nn.aggr import SumAggregation
from bcos.modules import BcosLinear, BcosSequential
from bcosgnn.explain import explain
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
SAVED_MODELS_DIR = SCRIPT_DIR / "saved_models"
RESULTS_DIR = SCRIPT_DIR / "results"

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _augment_with_normalized_pos(dataset):
    augmented = []
    for data in dataset:
        d = data.clone()
        pos = d.pos.float()
        pos_min = pos.min(dim=0).values
        pos_max = pos.max(dim=0).values
        denom = (pos_max - pos_min).clamp(min=1e-8)
        pos_norm = (pos - pos_min) / denom
        intensity = d.x.float()
        reciprocal_intensity = torch.cat([intensity, 1.0 - intensity], dim=-1)
        d.x = torch.cat([reciprocal_intensity, pos_norm], dim=-1)
        augmented.append(d)
    return augmented

def load_and_split_data(batch_size=64, add_pos_features=True):
    print("Loading preprocessed sparsified .pt splits...")
    candidate_roots = [
        PROJECT_ROOT / 'datasets' / 'mnistsp' / 'MNIST' / 'sparsified_pt_splits',
        PROJECT_ROOT / 'data' / 'MNIST' / 'sparsified_pt_splits',
        PROJECT_ROOT / 'shaique_updates' / 'codes' / 'MNISTsp' / 'data' / 'MNIST' / 'sparsified_pt_splits',
    ]
    split_root_env = os.environ.get('MNISTSP_SPLIT_ROOT')
    if split_root_env:
        candidate_roots.insert(0, Path(split_root_env).expanduser())

    split_root = next((r for r in candidate_roots if (r / 'train_sparsified.pt').exists()), None)
    if split_root is None:
        raise FileNotFoundError("Could not find saved sparsified split files.")

    train_dataset = torch.load(split_root / 'train_sparsified.pt', map_location='cpu', weights_only=False)
    val_dataset = torch.load(split_root / 'val_sparsified.pt', map_location='cpu', weights_only=False)
    test_dataset = torch.load(split_root / 'test_sparsified.pt', map_location='cpu', weights_only=False)

    if add_pos_features:
        train_dataset = _augment_with_normalized_pos(train_dataset)
        val_dataset = _augment_with_normalized_pos(val_dataset)
        test_dataset = _augment_with_normalized_pos(test_dataset)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    all_labels = torch.tensor([int(d.y.item()) for d in train_dataset + val_dataset + test_dataset])
    dataset_info = {
        'num_node_features': int(train_dataset[0].num_node_features),
        'num_classes': int(all_labels.unique().numel()),
        'num_edge_features': int(train_dataset[0].edge_attr.size(-1)) if hasattr(train_dataset[0], "edge_attr") and train_dataset[0].edge_attr is not None else 0
    }
    return train_loader, val_loader, test_loader, test_dataset, dataset_info


# --- Vanilla GINE model (from MNIST.py) ---
class VanillaGINE(nn.Module):
    def __init__(self, in_channels, edge_channels, hidden_channels, out_channels, num_layers=4, aggr="sum"):
        super().__init__()
        self.node_emb = nn.Linear(in_channels, hidden_channels)
        self.use_edge_attr = edge_channels > 0
        if self.use_edge_attr:
            self.edge_emb = nn.Linear(edge_channels, hidden_channels)
        else:
            self.edge_emb = None

        self.aggr_type = aggr
        if aggr == "attention":
            from torch_geometric.nn import GlobalAttention
            self.att_pool = GlobalAttention(nn.Sequential(nn.Linear(hidden_channels, 1)))

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_channels, 2 * hidden_channels),
                nn.BatchNorm1d(2 * hidden_channels),
                nn.ReLU(),
                nn.Linear(2 * hidden_channels, hidden_channels)
            )
            if aggr == "attention":
                from torch_geometric.nn.aggr import AttentionalAggregation
                conv_aggr = AttentionalAggregation(gate_nn=nn.Sequential(nn.Linear(hidden_channels, 1)))
            else:
                conv_aggr = aggr
            self.convs.append(GINEConv(nn=mlp, train_eps=True, aggr=conv_aggr))

        self.fc1 = nn.Linear(hidden_channels, hidden_channels // 2)
        self.fc2 = nn.Linear(hidden_channels // 2, out_channels)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.node_emb(x)
        if self.use_edge_attr and edge_attr is not None:
            edge_attr = self.edge_emb(edge_attr)
        else:
            edge_attr = x.new_zeros((edge_index.size(1), x.size(-1)))

        for conv in self.convs:
            x = conv(x, edge_index, edge_attr)
            x = F.relu(x)

        if self.aggr_type == "mean":
            x = global_mean_pool(x, batch)
        elif self.aggr_type == "max":
            x = global_max_pool(x, batch)
        elif self.aggr_type == "attention":
            x = self.att_pool(x, batch)
        else:
            x = global_add_pool(x, batch)

        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.fc2(x)
        return x


# --- BCos GIN model (from bcos_MNIST.py) ---
class BcosGINConvWithAggr(MessagePassing):
    def __init__(self, channels, b=2, max_out=1, eps=0.0, train_eps=False, aggr='add', **kwargs):
        kwargs.setdefault('aggr', aggr)
        super().__init__(**kwargs)
        self.transform = BcosSequential(
            *[
                BcosLinear(din, dout, b=b, max_out=max_out)
                for din, dout in zip(channels[:-1], channels[1:])
            ]
        )
        if train_eps:
            self.eps = torch.nn.Parameter(torch.tensor([eps], dtype=torch.float))
        else:
            self.register_buffer('eps', torch.tensor([eps], dtype=torch.float))

    def forward(self, x, edge_index):
        x_res = x
        out = self.propagate(edge_index, x=x)
        out = (1 + self.eps) * x_res + out
        return self.transform(out)

    def message(self, x_j):
        return x_j

class BCosGIN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=4, b=2, max_out=1, aggr="sum"):
        super().__init__()
        self.lin_node = BcosLinear(in_channels, hidden_channels, b=b, max_out=max_out)
        
        # map aggr name
        conv_aggr = aggr
        if aggr == "sum": conv_aggr = "add"
        
        if aggr == "attention":
            from torch_geometric.nn.aggr import AttentionalAggregation
            conv_aggr = AttentionalAggregation(gate_nn=BcosLinear(hidden_channels, 1, b=b, max_out=1))

        self.convs = torch.nn.ModuleList(
            [BcosGINConvWithAggr([hidden_channels, hidden_channels], b=b, max_out=max_out, train_eps=True, aggr=conv_aggr) for _ in range(num_layers)]
        )
        
        if aggr == "sum":
            self.agg = SumAggregation()
        elif aggr == "mean":
            from torch_geometric.nn.aggr import MeanAggregation
            self.agg = MeanAggregation()
        elif aggr == "max":
            from torch_geometric.nn.aggr import MaxAggregation
            self.agg = MaxAggregation()
        elif aggr == "attention":
            from torch_geometric.nn.aggr import AttentionalAggregation
            self.agg = AttentionalAggregation(gate_nn=BcosLinear(hidden_channels, 1, b=b, max_out=1))
            
        self.readout = BcosSequential(
            BcosLinear(hidden_channels, hidden_channels, b=b, max_out=max_out),
            BcosLinear(hidden_channels, out_channels, b=b, max_out=max_out),
        )

    def forward(self, x, edge_index, batch):
        x = self.lin_node(x)
        for conv in self.convs:
            x = conv(x, edge_index)
        x = self.agg(x, batch)
        out = self.readout(x)
        return out


# --- Training / Eval functions ---
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(DEVICE)
        optimizer.zero_grad()
        if isinstance(model, VanillaGINE):
            out = model(data.x, data.edge_index, getattr(data, 'edge_attr', None), data.batch)
        else:
            out = model(data.x, data.edge_index, data.batch)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for data in loader:
            data = data.to(DEVICE)
            if isinstance(model, VanillaGINE):
                out = model(data.x, data.edge_index, getattr(data, 'edge_attr', None), data.batch)
            else:
                out = model(data.x, data.edge_index, data.batch)
            loss = criterion(out, data.y)
            total_loss += loss.item() * data.num_graphs
            pred = torch.argmax(out, dim=1)
            all_preds.append(pred.cpu().numpy())
            all_labels.append(data.y.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(np.concatenate(all_labels), np.concatenate(all_preds))
    return avg_loss, acc

def get_bcos_node_scores(model, data):
    model_device = next(model.parameters()).device
    data = data.to(model_device)
    batch = torch.zeros(data.x.size(0), dtype=torch.long, device=model_device)
    # the explain method from bcosgnn.explain needs x, edge_index, batch
    node_contrib = explain(model, data.x, data.edge_index, batch).detach()
    node_scores = node_contrib.abs().sum(dim=1).cpu().numpy()
    gt_mask = data.node_mask.detach().cpu().numpy().reshape(-1).astype(int)
    return node_scores, gt_mask

def evaluate_bcos_explanations(model, dataset):
    model.eval()
    jaccards = []
    aurocs = []
    for idx in range(len(dataset)):
        data = dataset[idx].clone()
        if not hasattr(data, 'node_mask') or data.node_mask is None:
            continue
        scores, gt = get_bcos_node_scores(model, data)
        k = int(gt.sum())
        if k <= 0:
            continue
        top_k = np.argsort(scores)[-k:]
        pred = np.zeros_like(gt)
        pred[top_k] = 1
        intersection = np.logical_and(gt == 1, pred == 1).sum()
        union = np.logical_or(gt == 1, pred == 1).sum()
        jaccard = float(intersection / union) if union > 0 else 0.0
        jaccards.append(jaccard)
        if gt.min() != gt.max():
            aurocs.append(float(roc_auc_score(gt, scores)))
            
    mean_jacc = float(np.mean(jaccards)) if len(jaccards) else float('nan')
    mean_auroc = float(np.mean(aurocs)) if len(aurocs) else float('nan')
    return mean_jacc, mean_auroc

def run_experiment(
    experiment_name: str,
    train_loader, val_loader, test_loader, test_dataset, dataset_info,
    seed: int,
    epochs: int,
    early_stop_patience: int,
    min_delta: float,
):
    api_key = os.environ.get("WANDB_API_KEY")
    if api_key:
        wandb.login(key=api_key)
        
    wandb.init(
        project="agg_expt_mnistsp",
        name=f"{experiment_name}_seed_{seed}",
        group=experiment_name,
        config={
            "experiment": experiment_name,
            "seed": seed,
            "epochs": epochs
        }
    )

    set_seed(seed)
    
    aggr = experiment_name.split("_")[-1]
    is_bcos = experiment_name.startswith("bcos")

    if is_bcos:
        model = BCosGIN(
            in_channels=dataset_info['num_node_features'],
            hidden_channels=64,
            out_channels=dataset_info['num_classes'],
            num_layers=4,
            b=2.0,
            max_out=1,
            aggr=aggr
        ).to(DEVICE)
        lr = 5e-3
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = None
    else:
        model = VanillaGINE(
            in_channels=dataset_info['num_node_features'],
            edge_channels=dataset_info['num_edge_features'],
            hidden_channels=64,
            out_channels=dataset_info['num_classes'],
            num_layers=4,
            aggr=aggr
        ).to(DEVICE)
        lr = 1e-3
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    criterion = nn.CrossEntropyLoss()
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = SAVED_MODELS_DIR / f"best_{experiment_name}_seed_{seed}.pt"

    for epoch in range(1, epochs + 1):
        tr_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        
        if scheduler:
            scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        wandb.log({
            "epoch": epoch,
            "train/loss": tr_loss,
            "val/loss": val_loss,
            "val/acc": val_acc,
            "lr": current_lr
        })
        
        if val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            torch.save(best_state, checkpoint_path)
        else:
            epochs_without_improvement += 1
            
        if epochs_without_improvement >= early_stop_patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_acc = evaluate(model, test_loader, criterion)
    
    if is_bcos:
        test_jaccard, test_expl_auroc = evaluate_bcos_explanations(model, test_dataset)
    else:
        test_jaccard, test_expl_auroc = float("nan"), float("nan")

    wandb.log({
        "test/loss": test_loss,
        "test/acc": test_acc,
        "test/expl_auroc": test_expl_auroc,
        "test/jaccard": test_jaccard,
    })
    wandb.finish()

    return {
        "experiment": experiment_name,
        "seed": seed,
        "test_acc": test_acc,
        "test_expl_auroc": test_expl_auroc,
        "test_jaccard": test_jaccard,
    }

def main():
    print(f"Device: {DEVICE}")
    train_loader, val_loader, test_loader, test_dataset, dataset_info = load_and_split_data(batch_size=64, add_pos_features=True)
    
    SEEDS = [0, 1, 2]
    EPOCHS = 100
    EARLY_STOP_PATIENCE = 15
    MIN_DELTA = 0.0

    experiments = []
    for agg in ["sum", "mean", "max", "attention"]:
        experiments.append(f"vanilla_gin_{agg}")
        experiments.append(f"bcos_gin_{agg}")

    all_seed_rows = []
    
    for experiment_name in experiments:
        for seed in SEEDS:
            print(f"Running {experiment_name} | Seed: {seed}")
            result = run_experiment(
                experiment_name=experiment_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                test_dataset=test_dataset,
                dataset_info=dataset_info,
                seed=seed,
                epochs=EPOCHS,
                early_stop_patience=EARLY_STOP_PATIENCE,
                min_delta=MIN_DELTA,
            )
            all_seed_rows.append(result)
            print(result)

    df = pl.DataFrame(all_seed_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.write_csv(RESULTS_DIR / "mnistsp_all_seed_results.csv")
    
    # Calculate summary
    summary_rows = []
    for experiment_name in experiments:
        sub_df = df.filter(pl.col("experiment") == experiment_name)
        summary = {"experiment": experiment_name}
        for metric in ["test_acc", "test_expl_auroc", "test_jaccard"]:
            vals = sub_df[metric].to_numpy()
            summary[f"{metric}_mean"] = float(np.nanmean(vals))
            summary[f"{metric}_std"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(summary)
        
    df_summary = pl.DataFrame(summary_rows)
    df_summary.write_csv(RESULTS_DIR / "mnistsp_summary.csv")

    print("\nSummary:")
    print(df_summary)

if __name__ == "__main__":
    main()
