"""
End-to-end example: CheMeleon -> classification MPNN -> B-cosify -> fine-tune -> explain.

    python example_bcos_chemeleon.py --csv data.csv --smiles-col smiles --target-col label \
        --task binary            # or: --task multiclass   (labels 0..C-1)

Requires chemprop >= 2.1, lightning, rdkit, matplotlib.
"""
import argparse
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint

from chemprop import data, featurizers, models, nn
from rdkit import Chem

from bcos_chemprop import BRamp, bcosify, draw_explanation, explain, load_bcos_checkpoint

CHEMELEON_URL = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"


def load_chemeleon_mp():
    path = Path.home() / ".chemprop" / "chemeleon_mp.pt"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(CHEMELEON_URL, path)
    ckpt = torch.load(path, weights_only=True)
    print("CheMeleon hyper-parameters:", ckpt["hyper_parameters"])
    mp = nn.BondMessagePassing(**ckpt["hyper_parameters"])
    mp.load_state_dict(ckpt["state_dict"])
    return mp


def main(a):
    df = pd.read_csv(a.csv)
    smis, ys = df[a.smiles_col].tolist(), df[[a.target_col]].to_numpy(dtype=float)
    n_classes = int(np.nanmax(ys)) + 1

    # CheMeleon was pre-trained with the V2 multi-hot atom featuriser -- must match.
    feat = featurizers.SimpleMoleculeMolGraphFeaturizer(
        atom_featurizer=featurizers.MultiHotAtomFeaturizer.v2())
    dps = [data.MoleculeDatapoint.from_smi(s, y) for s, y in zip(smis, ys)]
    mols = [d.mol for d in dps]
    tr_i, va_i, te_i = data.make_split_indices(mols, "random", (0.8, 0.1, 0.1), seed=0)
    tr, va, te = data.split_data_by_indices(dps, tr_i, va_i, te_i)
    tr_ds, va_ds, te_ds = (data.MoleculeDataset(d[0], feat) for d in (tr, va, te))
    tr_dl = data.build_dataloader(tr_ds, num_workers=0)
    va_dl = data.build_dataloader(va_ds, num_workers=0, shuffle=False)
    te_dl = data.build_dataloader(te_ds, num_workers=0, shuffle=False)

    # 1) the usual CheMeleon classifier ...
    mp = load_chemeleon_mp()
    if a.task == "binary":
        head = nn.BinaryClassificationFFN(input_dim=mp.output_dim)
    else:
        head = nn.MulticlassClassificationFFN(n_classes=n_classes, input_dim=mp.output_dim)
    model = models.MPNN(mp, nn.MeanAggregation(), head, batch_norm=False,
                        init_lr=1e-4, max_lr=5e-4, final_lr=1e-4)

    # 2) ... B-cosified (warm start from the CheMeleon weights)
    model = bcosify(model, B=a.B)
    print(model)

    # 3) fine-tune; B ramps 1 -> a.B over the first `ramp` epochs
    ckpt_cb = ModelCheckpoint(dirpath="ckpt_bcos", monitor="val_loss", mode="min", save_last=True)
    trainer = pl.Trainer(max_epochs=a.epochs, accelerator="auto", devices=1,
                         callbacks=[BRamp(a.B, a.ramp), ckpt_cb], logger=False)
    trainer.fit(model, tr_dl, va_dl)
    trainer.test(model, te_dl)

    # Use the last checkpoint (guaranteed B = target). See BRamp docstring re. "best".
    model = load_bcos_checkpoint(ckpt_cb.last_model_path)

    # 4) explain a few test molecules
    out = Path("explanations"); out.mkdir(exist_ok=True)
    batch = next(iter(te_dl))
    bmg = batch.bmg
    ex = explain(model, bmg, contrast="runner_up" if a.task == "multiclass" else "mean")
    scores = ex.atom_scores_per_molecule(bmg)
    for k, s in enumerate(scores[:10]):
        mol = te[0][k].mol                   # same atom order as the featurised graph
        draw_explanation(mol, s, out / f"mol{k}_class{int(ex.target_class[k])}.png")
        print(f"{Chem.MolToSmiles(mol):60s} class={int(ex.target_class[k])} "
              f"p={ex.probs[k].max():.2f} score={ex.score[k]:+.3f} sum(atoms)={s.sum():+.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--smiles-col", default="smiles")
    p.add_argument("--target-col", default="label")
    p.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    p.add_argument("--B", type=float, default=2.0)
    p.add_argument("--ramp", type=int, default=5)
    p.add_argument("--epochs", type=int, default=30)
    main(p.parse_args())
