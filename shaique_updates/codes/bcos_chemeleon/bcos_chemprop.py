
from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from bcos import explanation_mode
from bcos.modules import BcosLinear
from torch import Tensor, nn

try:
    from lightning.pytorch.callbacks import Callback
except ImportError:  # pragma: no cover
    Callback = object

__all__ = [
    "BcosLinear", "bcosify", "set_B", "BRamp", "explain", "Explanation",
    "load_bcos_checkpoint", "head_type", "draw_explanation",
]

_ACTIVATIONS = (nn.ReLU, nn.LeakyReLU, nn.PReLU, nn.Tanh, nn.ELU, nn.SELU, nn.GELU)


# ======================================================================================
# B-cos conversion helpers
# ======================================================================================
class _OutputScaledBcosLinear(nn.Module):
    def __init__(self, base: BcosLinear):
        super().__init__()
        self.base = base
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) * self.log_scale.exp()


def _bcos_from_linear(lin: nn.Linear, B: float, out_scale: bool = False) -> nn.Module:
    base = BcosLinear(lin.in_features, lin.out_features, b=float(B), max_out=1)
    with torch.no_grad():
        base.linear.weight.copy_(lin.weight)
    base = base.to(device=lin.weight.device, dtype=lin.weight.dtype)
    if out_scale:
        return _OutputScaledBcosLinear(base).to(device=lin.weight.device, dtype=lin.weight.dtype)
    return base


def _remap_legacy_bcos_state_dict(model: nn.Module, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    target_keys = set(model.state_dict().keys())
    out = {}
    for key, value in state_dict.items():
        mapped = key
        if mapped not in target_keys and mapped.endswith(".weight"):
            candidate = mapped[:-7] + ".linear.weight"
            if candidate in target_keys:
                mapped = candidate
            else:
                candidate = mapped[:-7] + ".base.linear.weight"
                if candidate in target_keys:
                    mapped = candidate
        out[mapped] = value
    return out


# ======================================================================================
# Conversion
# ======================================================================================
def head_type(model) -> str:
    from chemprop.nn.predictors import BinaryClassificationFFN, MulticlassClassificationFFN
    p = model.predictor
    if isinstance(p, MulticlassClassificationFFN):
        return "multiclass"
    if isinstance(p, BinaryClassificationFFN):
        return "binary"
    return "regression"


def _check_supported(model):
    from chemprop.nn import predictors as P
    from chemprop.nn.agg import MeanAggregation, NormAggregation, SumAggregation

    unsupported = tuple(getattr(P, n) for n in (
        "BinaryDirichletFFN", "MulticlassDirichletFFN", "MveFFN", "EvidentialFFN",
        "QuantileFFN", "SpectralFFN") if hasattr(P, n))
    if isinstance(model.predictor, unsupported):
        raise TypeError(f"{type(model.predictor).__name__}: output passes through softplus/exp; "
                        "use BinaryClassificationFFN, MulticlassClassificationFFN or RegressionFFN")
    if not isinstance(model.agg, (MeanAggregation, SumAggregation, NormAggregation)):
        raise TypeError(f"{type(model.agg).__name__} is not linear; use mean/sum/norm aggregation")
    if not hasattr(model.message_passing, "W_i"):
        raise TypeError("multicomponent message passing is not handled by this helper")
    if model.message_passing.W_d is not None:
        warnings.warn("extra atom descriptors (V_d) will be part of the input but their "
                      "contributions are not returned by `explain`")


def bcosify(model, B: float = 2.0, keep_relu: bool = False):
    """Convert a chemprop.models.MPNN in place and return it."""
    _check_supported(model)

    mp = model.message_passing
    mp.W_i = _bcos_from_linear(mp.W_i, B)
    mp.W_h = _bcos_from_linear(mp.W_h, B)
    mp.W_o = _bcos_from_linear(mp.W_o, B)     # chemprop hard-codes a bias here -> dropped
    if mp.W_d is not None:
        mp.W_d = _bcos_from_linear(mp.W_d, B)
    if not keep_relu:
        mp.tau = nn.Identity()

    model.bn = nn.Identity()

    ffn = model.predictor.ffn                        # chemprop MLP: Sequential of Sequentials
    last = len(ffn) - 1
    for i, block in enumerate(ffn):
        for j, layer in enumerate(block):
            if isinstance(layer, nn.Linear):
                block[j] = _bcos_from_linear(layer, B, out_scale=(i == last))
            elif isinstance(layer, _ACTIVATIONS) and not keep_relu:
                block[j] = nn.Identity()

    model.hparams["bcos"] = {"B": B, "keep_relu": keep_relu}
    return model


def set_B(model, B: float):
    B = float(B)
    for m in model.modules():
        if isinstance(m, BcosLinear):
            m.b = B


class BRamp(Callback):
    """Ramp B linearly from 1 to target_B over the first `ramp_epochs` epochs.

    Only select checkpoints / early-stop on epochs >= ramp_epochs (e.g. ModelCheckpoint with
    a custom monitor, or start EarlyStopping after the ramp), otherwise the "best" model may
    have B < target_B.
    """

    def __init__(self, target_B: float = 2.0, ramp_epochs: int = 5):
        self.target_B, self.ramp_epochs = float(target_B), max(int(ramp_epochs), 1)

    def on_train_epoch_start(self, trainer, pl_module):
        t = min(trainer.current_epoch / self.ramp_epochs, 1.0)
        set_B(pl_module, 1.0 + t * (self.target_B - 1.0))
        pl_module.log("bcos_B", 1.0 + t * (self.target_B - 1.0))

    def on_train_end(self, trainer, pl_module):
        set_B(pl_module, self.target_B)


def load_bcos_checkpoint(path, map_location="cpu", keep_relu: bool = False):
    """Reload a Lightning checkpoint written while training a B-cosified MPNN."""
    from chemprop.models import MPNN

    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ckpt.get("hyper_parameters", {}).get("bcos", {"B": 2.0, "keep_relu": keep_relu})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MPNN.load_from_checkpoint(path, map_location=map_location, strict=False)
    bcosify(model, B=cfg["B"], keep_relu=cfg["keep_relu"])
    state_dict = _remap_legacy_bcos_state_dict(model, ckpt["state_dict"])
    model.load_state_dict(state_dict, strict=True)
    return model.eval()


# ======================================================================================
# Explanation
# ======================================================================================
@dataclass
class Explanation:
    atom: Tensor          # (n_atoms,)  contribution of each atom's own feature vector x_v
    bond: Tensor          # (n_edges,)  contribution of each *directed* bond feature e_uv
    score: Tensor         # (n_mols,)   the explained quantity (sum of all contributions)
    target_class: Tensor  # (n_mols,)   class whose evidence is explained
    probs: Tensor         # (n_mols, C) predicted class probabilities for the chosen task

    def atom_scores(self, bmg) -> Tensor:
        """One score per atom: own contribution + half of every incident directed bond."""
        s = self.atom.clone()
        half = 0.5 * self.bond
        s.index_add_(0, bmg.edge_index[0], half)
        s.index_add_(0, bmg.edge_index[1], half)
        return s

    def atom_scores_per_molecule(self, bmg) -> list:
        s = self.atom_scores(bmg).cpu()
        counts = torch.bincount(bmg.batch.cpu(), minlength=len(self.score)).tolist()
        return [t.numpy() for t in torch.split(s, counts)]


def explain(model, bmg, V_d=None, X_d=None, task: int = 0, target_class=None,
            contrast: str = "mean", check: bool = True) -> Explanation:
    r"""
    Exact contribution maps for a B-cosified MPNN.

    binary     : score = logit of `target_class` (default 1, i.e. log p1/p0). target_class=0
                 flips the sign. Positive contributions push towards target_class.
    multiclass : target_class defaults to the predicted class (per molecule); int or (n_mols,)
                 tensor to fix it. Explained score depends on `contrast`:
                   "none"      z_c                      (raw logit; softmax is shift-invariant,
                                                         so this contains a class-agnostic part)
                   "mean"      z_c - mean_{k!=c} z_k    (default)
                   "runner_up" z_c - z_r, r = argmax_{k!=c} z_k (the decision margin)
    regression : score = output on the standardised target scale (multiply by the scaler's std
                 for real units; the mean is an offset no input accounts for).

    All of these are linear in the logits, so the decomposition stays exact.
    """
    was_training = model.training
    model.eval()
    kind = head_type(model)
    try:
        with torch.enable_grad(), explanation_mode(model):
            bmg.V = bmg.V.detach().clone().requires_grad_(True)
            bmg.E = bmg.E.detach().clone().requires_grad_(True)

            Z = model.fingerprint(bmg, V_d, X_d)
            raw = model.predictor.ffn(Z)               # pre-sigmoid / pre-softmax logits
            n = raw.shape[0]

            if kind == "multiclass":
                C = model.predictor.n_classes
                logits = raw.reshape(n, -1, C)[:, task, :]                    # (n, C)
                probs = logits.softmax(-1).detach()
                if target_class is None:
                    tc = logits.argmax(-1).detach()
                elif isinstance(target_class, int):
                    tc = torch.full((n,), target_class, dtype=torch.long, device=raw.device)
                else:
                    tc = torch.as_tensor(target_class, dtype=torch.long, device=raw.device)
                z_c = logits.gather(1, tc[:, None]).squeeze(1)
                if contrast == "none":
                    score = z_c
                elif contrast == "mean":
                    score = z_c - (logits.sum(1) - z_c) / (C - 1)
                elif contrast == "runner_up":
                    other = logits.detach().masked_fill(F.one_hot(tc, C).bool(), float("-inf"))
                    r = other.argmax(1)
                    score = z_c - logits.gather(1, r[:, None]).squeeze(1)
                else:
                    raise ValueError(f"unknown contrast {contrast!r}")

            elif kind == "binary":
                z = raw[:, task]
                p1 = z.sigmoid().detach()
                probs = torch.stack([1 - p1, p1], dim=1)
                if target_class is None:
                    target_class = 1
                tc = torch.as_tensor(target_class, dtype=torch.long, device=raw.device)
                tc = tc.expand(n) if tc.dim() == 0 else tc
                score = torch.where(tc == 1, z, -z)

            else:  # regression
                score = raw[:, task]
                tc = torch.zeros(n, dtype=torch.long, device=raw.device)
                probs = torch.empty(n, 0, device=raw.device)

            gV, gE = torch.autograd.grad(score.sum(), (bmg.V, bmg.E))

        atom = (bmg.V * gV).sum(1).detach()
        bond = (bmg.E * gE).sum(1).detach()
        score = score.detach()

        if check and V_d is None and X_d is None:
            total = torch.zeros_like(score).index_add_(0, bmg.batch, atom)
            total.index_add_(0, bmg.batch[bmg.edge_index[0]], bond)
            rel = (total - score).abs().max() / (score.abs().max() + 1e-8)
            if rel > 1e-3:
                raise RuntimeError(f"decomposition not exact (rel. error {rel:.2e}): some layer "
                                   "is still affine (bias / BatchNorm / X_d scaling?)")
        bmg.V, bmg.E = bmg.V.detach(), bmg.E.detach()
        return Explanation(atom, bond, score, tc, probs)
    finally:
        model.train(was_training)


# ======================================================================================
# Visualisation (optional, needs RDKit + matplotlib)
# ======================================================================================
def draw_explanation(mol, scores, path=None, size=(400, 400)):
    """Red = supports the explained class, blue = against. `mol` must have the atom order used
    by chemprop's featuriser (true for MoleculeDatapoint.from_smi with default settings)."""
    from rdkit.Chem.Draw import SimilarityMaps, rdMolDraw2D

    d = rdMolDraw2D.MolDraw2DCairo(*size)
    w = [float(s) for s in scores]
    m = max(abs(x) for x in w) or 1.0
    SimilarityMaps.GetSimilarityMapFromWeights(mol, [x / m for x in w], draw2d=d,
                                               colorMap="bwr", contourLines=0)
    d.FinishDrawing()
    png = d.GetDrawingText()
    if path is not None:
        with open(path, "wb") as f:
            f.write(png)
    return png
