# B-cosifying Chemprop with CheMeleon Weights

This note explains exactly how `bcos_chemprop.py` converts a Chemprop model (initialized with CheMeleon message-passing weights) into a B-cos model while preserving a warm start and enabling faithful attributions.

---

## 1) Goal in One Sentence

Start from a pretrained CheMeleon message-passing block, replace affine linear maps with B-cos dynamic-linear maps, fine-tune, and then explain predictions using exact `grad * input` under B-cos explanation mode.

---

## 2) What “B-cosify” Means Here

In this pipeline, we replace each `nn.Linear` with `bcos.modules.BcosLinear`, copy over the same weight values, and optionally remove non-linear activations to preserve decomposition exactness.

The B-cos layer acts like a dynamic linear map:

$$
f(x)_j = |\cos(x,w_j)|^{B-1}(\hat w_j^\top x),\quad \hat w_j = \frac{w_j}{\|w_j\|}
$$

So globally the network can be interpreted as input-dependent linearization, and under `explanation_mode`, `grad * input` gives faithful contributions.

---

## 3) Core Conversion Helpers (`bcos_chemprop.py`)

### 3.1 Output scaling wrapper

The last predictor block can include a learnable scalar multiplier (`log_scale`) that is constant w.r.t. input.

```python
class _OutputScaledBcosLinear(nn.Module):
    def __init__(self, base: BcosLinear):
        super().__init__()
        self.base = base
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) * self.log_scale.exp()
```

Why this is okay for explanations: multiplying by a scalar independent of input preserves exact contribution decomposition up to that scalar.

### 3.2 Linear -> B-cos replacement with warm start

```python
def _bcos_from_linear(lin: nn.Linear, B: float, out_scale: bool = False) -> nn.Module:
    base = BcosLinear(lin.in_features, lin.out_features, b=float(B), max_out=1)
    with torch.no_grad():
        base.linear.weight.copy_(lin.weight)
    base = base.to(device=lin.weight.device, dtype=lin.weight.dtype)
    if out_scale:
        return _OutputScaledBcosLinear(base).to(device=lin.weight.device, dtype=lin.weight.dtype)
    return base
```

Key point: this is the **warm start**. You keep the learned CheMeleon/Chemprop weights and only change the operator class.

---

## 4) Full Model B-cosification (`bcosify`)

```python
def bcosify(model, B: float = 2.0, keep_relu: bool = False):
    _check_supported(model)

    mp = model.message_passing
    mp.W_i = _bcos_from_linear(mp.W_i, B)
    mp.W_h = _bcos_from_linear(mp.W_h, B)
    mp.W_o = _bcos_from_linear(mp.W_o, B)
    if mp.W_d is not None:
        mp.W_d = _bcos_from_linear(mp.W_d, B)
    if not keep_relu:
        mp.tau = nn.Identity()

    model.bn = nn.Identity()

    ffn = model.predictor.ffn
    last = len(ffn) - 1
    for i, block in enumerate(ffn):
        for j, layer in enumerate(block):
            if isinstance(layer, nn.Linear):
                block[j] = _bcos_from_linear(layer, B, out_scale=(i == last))
            elif isinstance(layer, _ACTIVATIONS) and not keep_relu:
                block[j] = nn.Identity()

    model.hparams["bcos"] = {"B": B, "keep_relu": keep_relu}
    return model
```

What gets replaced:
- Message-passing linear maps (`W_i`, `W_h`, `W_o`, optional `W_d`)
- Predictor FFN linear layers

What gets neutralized (for exactness):
- Optional activations (`tau`, FFN activations)
- BatchNorm (`model.bn = nn.Identity()`)

---

## 5) B Ramping During Training

`BRamp` gradually increases $B$ from 1 to target value across first epochs:

```python
class BRamp(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        t = min(trainer.current_epoch / self.ramp_epochs, 1.0)
        set_B(pl_module, 1.0 + t * (self.target_B - 1.0))
```

Why ramp: smoother optimization than jumping directly to a large $B$.

---

## 6) Exact Explanations

The explainer runs under:

```python
with torch.enable_grad(), explanation_mode(model):
    ...
```

Then computes:
- Atom contributions: `(bmg.V * gV).sum(1)`
- Bond contributions: `(bmg.E * gE).sum(1)`

with `gV, gE = autograd.grad(score.sum(), (bmg.V, bmg.E))`.

There is also a reconstruction check:

```python
rel = (total - score).abs().max() / (score.abs().max() + 1e-8)
if rel > 1e-3:
    raise RuntimeError(...)
```

This verifies the decomposition matches the explained score.

---

## 7) Checkpoint Compatibility (Legacy vs New Naming)

Because old local code used a custom `BcosLinear`, parameter names may differ. The helper remaps keys before loading:

```python
def _remap_legacy_bcos_state_dict(model, state_dict):
    ...
    if mapped.endswith(".weight"):
        # try .linear.weight or .base.linear.weight
```

So previously trained B-cos checkpoints still load after the refactor.

---

## 8) End-to-End Flow in `example_bcos_chemeleon.py`

### Step A — Load CheMeleon message-passing weights

```python
ckpt = torch.load(path, weights_only=True)
mp = nn.BondMessagePassing(**ckpt["hyper_parameters"])
mp.load_state_dict(ckpt["state_dict"])
```

### Step B — Build Chemprop model around that pretrained MP block

```python
model = models.MPNN(mp, nn.MeanAggregation(), head, batch_norm=False, ...)
```

### Step C — B-cosify with warm start

```python
model = bcosify(model, B=a.B)
```

### Step D — Fine-tune with B ramp

```python
trainer = pl.Trainer(..., callbacks=[BRamp(a.B, a.ramp), ckpt_cb])
trainer.fit(model, tr_dl, va_dl)
```

### Step E — Reload final checkpoint and explain

```python
model = load_bcos_checkpoint(ckpt_cb.last_model_path)
ex = explain(model, bmg, contrast="runner_up" if a.task == "multiclass" else "mean")
```

### Step F — Visualize atom-level evidence

```python
scores = ex.atom_scores_per_molecule(bmg)
draw_explanation(mol, s, out / f"mol{k}_class{int(ex.target_class[k])}.png")
```

---

## 9) Important Practical Notes

1. **Featurizer must match pretraining**
   - The script uses `MultiHotAtomFeaturizer.v2()` because CheMeleon was trained with it.

2. **Aggregation must be linear for exact decomposition**
   - Supported: mean/sum/norm aggregation.

3. **Biases/nonlinearities reduce exactness**
   - Conversion intentionally removes or bypasses them where possible.

4. **Use last checkpoint after ramp**
   - `save_last=True` is important because “best” validation checkpoint may occur before $B$ reaches target.

---

## 10) When to Use `BRamp` (Quick Decision Table)

| Scenario | Use `BRamp`? | Why |
|---|---|---|
| Converting a **pretrained** Chemprop/CheMeleon model (`Linear -> BcosLinear`) | **Yes (recommended)** | You are changing the operator class after pretraining; ramping reduces early optimization shock. |
| Training a B-cos model **from scratch** (GIN/GINE/MPNN) with stable loss | **Optional** | No warm-start mismatch; fixed `B` often works directly. |
| Early epochs show unstable loss / divergence / sudden performance drop | **Yes (strongly)** | Start near linear regime (`B≈1`) and increase gradually to target. |
| Very small/simple dataset, conservative LR, stable training | **Maybe not needed** | Optimization may already be smooth without a schedule. |
| Need maximum reproducibility across seeds/hardware | **Usually yes** | Ramp often reduces run-to-run variance during the first epochs. |

Practical default: if unsure, use `BRamp(target_B=2.0, ramp_epochs=5)`.

---

## 11) 30-Second Supervisor Pitch

We initialize Chemprop with CheMeleon pretrained message-passing weights, then structurally replace linear maps with B-cos dynamic-linear layers while copying the same weights (warm start). We fine-tune with a ramped $B$ schedule for stability. At inference-time explanation, we run under B-cos `explanation_mode` and compute `grad * input` on atom and bond features, with a numerical exactness check to ensure the contributions sum back to the selected explained score.
