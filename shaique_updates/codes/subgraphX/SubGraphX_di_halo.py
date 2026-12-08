import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.append("/home/moso00002/bcosgnn/bcosgnn")
sys.path.append("/home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/agg_experiments")

from GINE_Di_Halo_agg import (
	EvalModelAdapter,
	ZincProcessedDataset,
	build_vanilla_model,
	evaluate_loader,
	make_loader,
	set_seed,
	split_train_val_test,
	train_one_epoch,
)
from subgraphx_core import SubGraphXExplainer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR / "saved_models"
RESULTS_DIR = SCRIPT_DIR / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _sync_if_cuda():
	if torch.cuda.is_available():
		torch.cuda.synchronize()


def _get_gt_node_mask(data):
	if hasattr(data, "explanation_mask") and data.explanation_mask is not None:
		gt = data.explanation_mask
	elif hasattr(data, "explaination_mask") and data.explaination_mask is not None:
		gt = data.explaination_mask
	elif hasattr(data, "node_mask") and data.node_mask is not None:
		gt = data.node_mask
	else:
		return None
	return gt.squeeze().detach().cpu().numpy().astype(int)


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


def evaluate_subgraphx(model, test_data, num_classes, max_steps=30, min_subgraph_size=5, num_rollouts=5, warmup=2, max_graphs=None):
	model.eval()
	eval_model = EvalModelAdapter(model).to(DEVICE)
	eval_model.eval()

	explainer = SubGraphXExplainer(
		model=eval_model,
		num_classes=num_classes,
		max_steps=max_steps,
		min_subgraph_size=min_subgraph_size,
		num_rollouts=num_rollouts,
	)

	graphs = test_data[:max_graphs] if max_graphs is not None else test_data
	valid_graphs = []
	for data in graphs:
		gt_mask = _get_gt_node_mask(data)
		if gt_mask is None:
			continue
		if gt_mask.sum() == 0:
			continue
		valid_graphs.append(data)

	for data in valid_graphs[:warmup]:
		data_t = data.to(DEVICE)
		target_class = int(data_t.y.item())
		_ = explainer.explain(data_t, target_class=target_class)

	jaccards = []
	aurocs = []
	times_ms = []

	print("Evaluating SubGraphX explanations...")
	for data in valid_graphs:
		data_t = data.to(DEVICE)
		gt_mask = _get_gt_node_mask(data_t)
		k = int(gt_mask.sum())

		target_class = int(data_t.y.item())
		_sync_if_cuda()
		t0 = time.perf_counter()
		node_scores, _ = explainer.explain(data_t, target_class=target_class)
		_sync_if_cuda()
		t1 = time.perf_counter()

		times_ms.append((t1 - t0) * 1000.0)
		node_scores = np.asarray(node_scores, dtype=float)

		top_k = set(np.argsort(node_scores)[-k:].tolist())
		gt_set = set(np.where(gt_mask == 1)[0].tolist())
		inter = len(gt_set & top_k)
		union = len(gt_set | top_k)
		jaccards.append(inter / union if union > 0 else 0.0)

		if gt_mask.sum() != len(gt_mask):
			try:
				aurocs.append(roc_auc_score(gt_mask, node_scores))
			except Exception:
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

	return (
		float(np.mean(jaccards)) if jaccards else float("nan"),
		float(np.mean(aurocs)) if aurocs else float("nan"),
		timing,
	)


def train_and_eval_model(
	experiment_name,
	build_model_fn,
	train_loader,
	val_loader,
	test_loader,
	test_data,
	seed,
	epochs,
	lr,
	early_stop_patience,
	min_delta,
	num_classes,
):
	print(f"--- Training {experiment_name} (Seed {seed}) ---")
	model = build_model_fn()
	criterion = CrossEntropyLoss()
	optimizer = torch.optim.Adam(model.parameters(), lr=lr)
	scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6)

	best_state = None
	best_val_loss = float("inf")
	best_epoch = -1
	epochs_without_improvement = 0
	checkpoint_path = MODELS_DIR / f"best_{experiment_name}_seed_{seed}_subgraphx.pt"

	_sync_if_cuda()
	train_start = time.perf_counter()

	for epoch in range(1, epochs + 1):
		tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
		val_metrics = evaluate_loader(model, val_loader, criterion, num_classes=num_classes)
		scheduler.step(val_metrics["loss"])

		if epoch % 10 == 0 or epoch == 1:
			print(
				f"Epoch {epoch:03d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
				f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} | "
				f"lr={optimizer.param_groups[0]['lr']:.2e}"
			)

		if (best_val_loss - val_metrics["loss"]) > min_delta:
			best_val_loss = val_metrics["loss"]
			best_epoch = epoch
			best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
			epochs_without_improvement = 0
			torch.save(
				{
					"experiment": experiment_name,
					"seed": seed,
					"best_epoch": best_epoch,
					"best_val_loss": float(best_val_loss),
					"model_state_dict": best_state,
				},
				checkpoint_path,
			)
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

	test_metrics = evaluate_loader(model, test_loader, criterion, num_classes=num_classes)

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
	test_f1 = f1_score(all_labels_np, all_preds_np, average="macro")

	test_process_total_s = benchmark_test_inference_total(model, test_loader)
	test_jaccard, test_expl_auroc, timing = evaluate_subgraphx(model, test_data, num_classes=num_classes)

	print("\n--- Final Test Metrics ---")
	print(f"Experiment : {experiment_name}")
	print(f"Test Acc   : {test_metrics['acc']:.4f}")
	print(f"Test F1    : {test_f1:.4f}")
	print(f"Test AUROC : {test_metrics['clf_auroc']:.4f}")
	print("Explainer  : subgraphx")
	print(f"Jaccard    : {test_jaccard:.4f}")
	print(f"Expl AUROC : {test_expl_auroc:.4f}")
	print(f"Train Time : {train_time_s:.2f}s")
	print(f"Test Infer : {test_process_total_s:.2f}s")
	print(f"Expl Time  : {timing['total_s']:.2f}s ({timing['mean_ms']:.2f} ms/graph)")
	print("--------------------------\n")

	return {
		"experiment": experiment_name,
		"expl_method": "subgraphx",
		"seed": seed,
		"test_acc": float(test_metrics["acc"]),
		"test_f1": float(test_f1),
		"test_clf_auroc": float(test_metrics["clf_auroc"]),
		"test_jaccard": float(test_jaccard),
		"test_expl_auroc": float(test_expl_auroc),
		"train_time_s": float(train_time_s),
		"test_process_total_s": float(test_process_total_s),
		"explain_total_s": float(timing["total_s"]),
		"mean_ms": float(timing["mean_ms"]),
		"median_ms": float(timing["median_ms"]),
		"p90_ms": float(timing["p90_ms"]),
		"graphs_per_s": float(timing["graphs_per_s"]),
		"n_graphs": int(timing["n_graphs"]),
	}


def _fmt_mean_std(exp_df, metric):
	m = exp_df[metric].mean()
	s = exp_df[metric].std() if len(exp_df) > 1 else 0.0
	return f"{m:.2f}±{s:.2f}"


def main():
	print(f"Device: {DEVICE}")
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

		def build_van():
			return build_vanilla_model(node_size, edge_size, hidden_dim, num_classes, aggr="sum")

		result = train_and_eval_model(
			experiment_name="vanilla_gine_sum",
			build_model_fn=build_van,
			train_loader=train_loader,
			val_loader=val_loader,
			test_loader=test_loader,
			test_data=test_data,
			seed=seed,
			epochs=epochs,
			lr=lr,
			early_stop_patience=early_stop_patience,
			min_delta=min_delta,
			num_classes=num_classes,
		)

		result["end_to_end_s"] = float(time.perf_counter() - seed_start)
		all_results.append(result)

	df = pl.DataFrame(all_results)
	print("\nAll Results:")
	print(df)

	exp_df = df.filter(pl.col("experiment") == "vanilla_gine_sum")
	summary_df = pl.DataFrame(
		[
			{
				"experiment": "vanilla_gine_sum",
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
		]
	)

	print("\nSummary Results:")
	print(summary_df)

	df.write_csv(RESULTS_DIR / "subgraphx_di_halo_results.csv")
	summary_df.write_csv(RESULTS_DIR / "subgraphx_di_halo_summary.csv")
	print("Saved CSV results.")


if __name__ == "__main__":
	main()
