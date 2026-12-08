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
import matplotlib.patches as mpatches

sys.path.append("/home/moso00002/bcosgnn/bcosgnn")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/agg_experiments")

from torch_geometric.utils import to_networkx
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau

from GINE_Di_Halo_agg import (
    build_vanilla_model, build_bcos_model, train_one_epoch, evaluate_loader,
    ZincProcessedDataset, split_train_val_test, make_loader, set_seed, EvalModelAdapter
)
from bcosgnn.evaluation import evaluate_auroc_edge, evaluate_jaccard_edge

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/explainer_baselines")
MODELS_DIR = BASE_DIR / "saved_models"
RESULTS_DIR = BASE_DIR / "results"
ENABLE_PLOTTING = False
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def get_bcos_edge_attributions(model, data):
    from bcosgnn.explain_edge_attr import explain
    data = data.to(DEVICE)
    batch = torch.zeros(data.x.size(0), dtype=torch.long, device=DEVICE)
    attr = explain(model, data.x, data.edge_index, data.edge_attr, batch, target=None)
    if attr["edge_attr"] is not None:
        edge_attr = attr["edge_attr"].sum(dim=-1).abs()
    else:
        node_attr = attr["x"].sum(dim=-1).abs()
        row, col = data.edge_index
        edge_attr = node_attr[row] + node_attr[col]
    return edge_attr.cpu()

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

ATOM_MAP = {0: 6, 1: 7, 2: 8, 3: 16, 4: 9, 5: 17, 6: 35, 7: 53, 8: 15}
CLASS_LABELS = [
    "di_chloro_ortho", "di_chloro_meta", "di_chloro_para",
    "di_fluoro_ortho", "di_fluoro_meta", "di_fluoro_para",
    "di_bromo_ortho", "di_bromo_meta", "di_bromo_para",
]

def draw_rdkit_hd_mixed(mol, atom_colors=None):
    from PIL import Image
    from rdkit.Chem import AllChem
    from rdkit.Chem.Draw import rdMolDraw2D

    width, height = 800, 800
    d2d = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = d2d.drawOptions()
    opts.minFontSize = 50
    opts.maxFontSize = 70
    opts.bondLineWidth = 7
    opts.highlightBondWidthMultiplier = 1
    opts.padding = 0.05

    if not mol.GetNumConformers():
        AllChem.Compute2DCoords(mol)

    if atom_colors:
        d2d.DrawMolecule(mol, highlightAtoms=list(atom_colors.keys()), highlightAtomColors=atom_colors)
    else:
        d2d.DrawMolecule(mol)

    d2d.FinishDrawing()
    return Image.open(io.BytesIO(d2d.GetDrawingText()))

def pyg_to_rdkit(data):
    from rdkit import Chem

    mol = Chem.RWMol()
    for i in range(data.num_nodes):
        if data.x.dim() > 1:
            atom_idx = int(data.x[i].argmax().item())
        else:
            atom_idx = int(data.x[i].item())
        mol.AddAtom(Chem.Atom(ATOM_MAP.get(atom_idx, 6)))

    edge_index = data.edge_index.detach().cpu().numpy()
    for k in range(edge_index.shape[1]):
        u, v = int(edge_index[0, k]), int(edge_index[1, k])
        if u < v:
            mol.AddBond(u, v, Chem.BondType.SINGLE)

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    return mol

def get_best_example_per_class(dataset, num_classes, seed=999):
    candidates_strict = {c: [] for c in range(num_classes)}
    candidates_loose = {c: [] for c in range(num_classes)}

    np.random.seed(seed)
    indices = np.random.permutation(len(dataset))

    for idx in indices:
        if all(len(candidates_strict[c]) > 0 for c in range(num_classes)):
            break

        d = dataset[int(idx)]
        y = int(d.y.item()) if torch.is_tensor(d.y) else int(d.y)

        has_mask = hasattr(d, "explanation_mask") and d.explanation_mask is not None
        if not has_mask:
            continue

        candidates_loose[y].append(int(idx))

        if 12 <= d.num_nodes <= 28:
            candidates_strict[y].append(int(idx))

    selected = []
    for c in range(num_classes):
        if candidates_strict[c]:
            selected.append(candidates_strict[c][0])
        elif candidates_loose[c]:
            selected.append(candidates_loose[c][0])
        else:
            raise ValueError(f"Could not find valid example for Class {c}")

    return selected

def plot_visualizations(seed, test_dataset, vanilla_model, bcos_model):
    from bcosgnn.explain_edge_attr import explain as explain_edge_attr

    _ = vanilla_model
    eval_bcos = EvalModelAdapter(bcos_model).to(DEVICE)
    eval_bcos.eval()

    num_classes = len({int(d.y.item()) if torch.is_tensor(d.y) else int(d.y) for d in test_dataset})
    selected_indices = get_best_example_per_class(test_dataset, num_classes=num_classes, seed=999)
    cols = len(selected_indices)

    fig, axes = plt.subplots(2, cols, figsize=(5 * cols, 15), dpi=300)

    for col, idx in enumerate(selected_indices):
        data = test_dataset[idx].clone().to(DEVICE)
        data.batch = torch.zeros(data.x.size(0), dtype=torch.long, device=DEVICE)
        true_cls = int(data.y.item()) if torch.is_tensor(data.y) else int(data.y)

        mol = pyg_to_rdkit(data)

        gt_indices = set()
        if hasattr(data, "explanation_mask") and data.explanation_mask is not None:
            mask = data.explanation_mask.detach().cpu().numpy().reshape(-1)
            gt_indices = set(int(i) for i in np.where(mask > 0)[0])

        gt_colors = {i: (0.2, 0.6, 1.0) for i in gt_indices}
        img_gt = draw_rdkit_hd_mixed(mol, atom_colors=gt_colors)
        axes[0, col].imshow(img_gt)

        label_text = CLASS_LABELS[true_cls] if 0 <= true_cls < len(CLASS_LABELS) else f"Class {true_cls}"
        axes[0, col].set_title(label_text, fontsize=26, fontweight='bold', pad=15)
        axes[0, col].axis('off')

        with torch.no_grad():
            logits = eval_bcos(data.x, data.edge_index, data.edge_attr, data.batch)
            pred_cls = int(logits.argmax(dim=-1).item())
        pred_label_text = CLASS_LABELS[pred_cls] if 0 <= pred_cls < len(CLASS_LABELS) else f"Class {pred_cls}"

        contrib = explain_edge_attr(
            eval_bcos,
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch,
            target=pred_cls,
        )
        scores = contrib['x'].abs().sum(dim=-1).detach().cpu().numpy()

        k = len(gt_indices) if len(gt_indices) > 0 else 5
        top_k_idx = np.argsort(scores)[-k:]
        pred_indices = set(int(i) for i in top_k_idx)

        intersection = len(gt_indices.intersection(pred_indices))
        union = len(gt_indices.union(pred_indices))
        jaccard = intersection / union if union > 0 else 0.0

        pred_colors = {}
        for node_idx in pred_indices:
            if node_idx in gt_indices:
                pred_colors[node_idx] = (0.2, 0.8, 0.2)
            else:
                pred_colors[node_idx] = (0.9, 0.2, 0.2)

        img_pred = draw_rdkit_hd_mixed(mol, atom_colors=pred_colors)
        axes[1, col].imshow(img_pred)
        axes[1, col].set_title(f"Jaccard: {jaccard:.2f}", fontsize=26, fontweight='bold', pad=15)
        axes[1, col].text(
            0.5,
            0.05,
            f"Pred: {pred_label_text}",
            transform=axes[1, col].transAxes,
            ha='center',
            fontsize=22,
            fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round,pad=0.4'),
        )
        axes[1, col].axis('off')

    fig.text(0.01, 0.75, "Ground Truth\n(Target Motif)", ha='left', va='center', rotation=90, fontsize=32, fontweight='bold')
    fig.text(0.01, 0.25, "B-Cos Explanations\n(Top-k Nodes)", ha='left', va='center', rotation=90, fontsize=32, fontweight='bold')

    legend_elements = [
        mpatches.Patch(color=(0.2, 0.6, 1.0), label='Ground Truth (Target Atom)'),
        mpatches.Patch(color=(0.2, 0.8, 0.2), label='True Positive (Correct)'),
        mpatches.Patch(color=(0.9, 0.2, 0.2), label='False Positive (Wrong Prediction)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.01), frameon=True, fontsize=24, borderpad=1, edgecolor='gray')

    pdf_path = RESULTS_DIR / f"di_halo_explainer_comparisons_seed_{seed}.pdf"
    plt.suptitle("Benzene Explanation Quality Analysis", fontsize=36, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0.06, 0.12, 1, 0.97])
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f"Saved {pdf_path}")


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
    checkpoint_path = MODELS_DIR / f"best_{experiment_name}_seed_{seed}.pt"
    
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
            
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif best_state is not None:
        model.load_state_dict(best_state)
        
    eval_model = EvalModelAdapter(model).to(DEVICE)
    test_metrics = evaluate_loader(model, test_loader, criterion, num_classes=num_classes)
    
    if do_expl_metrics:
        test_jaccard = float(evaluate_jaccard_edge(eval_model, test_data, method=expl_method))
        test_expl_auroc = float(evaluate_auroc_edge(eval_model, test_data, method=expl_method))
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
    
    return {
        "experiment": experiment_name,
        "expl_method": expl_method,
        "seed": seed,
        "test_acc": float(test_metrics["acc"]),
        "test_clf_auroc": float(test_metrics["clf_auroc"]),
        "test_jaccard": test_jaccard,
        "test_expl_auroc": test_expl_auroc,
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
    b = 2.0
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
        
        # Train Vanilla GINE (SUM)
        def build_van():
            return build_vanilla_model(node_size, edge_size, hidden_dim, num_classes, aggr="sum")
        
        van_res, van_model = train_and_eval_model("vanilla_gine_sum", build_van, dataset, train_loader, val_loader, test_loader, test_data,
                                                  seed, epochs, lr, early_stop_patience, min_delta, num_classes, do_expl_metrics=True, expl_method="input_x_gradient")
        
        # Train B-cos GINE (SUM)
        def build_bc():
            return build_bcos_model(node_size, edge_size, num_classes, hidden_dim, "readout_then_agg", b, "sum")
            
        bc_res, bc_model = train_and_eval_model("bcos_gine_readout_then_agg_sum", build_bc, dataset, train_loader, val_loader, test_loader, test_data,
                                                seed, epochs, lr, early_stop_patience, min_delta, num_classes, do_expl_metrics=True, expl_method="explain")
        
        all_results.append(van_res)
        all_results.append(bc_res)
        
        if ENABLE_PLOTTING:
            plot_visualizations(seed, test_data, van_model, bc_model)
        else:
            print("Skipping plotting (ENABLE_PLOTTING=False)")
        
    df = pl.DataFrame(all_results)
    print("\nAll Results:")
    print(df)
    
    # Calculate Summary
    summary_rows = []
    for exp in ["vanilla_gine_sum", "bcos_gine_readout_then_agg_sum"]:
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
    
    df.write_csv(RESULTS_DIR / "di_halo_baseline_results.csv")
    summary_df.write_csv(RESULTS_DIR / "di_halo_baseline_summary.csv")
    print("Saved CSV results.")
    
if __name__ == "__main__":
    main()
