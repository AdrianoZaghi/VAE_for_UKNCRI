import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

import common as C
from VAE import load_VAE_from_path

"""
generate.py
===========
Generates synthetic data from a model trained with train.py, with the same columns
as the original dataset.

In long mode, unrealistic trajectories (violating the transition matrix) are discarded
and resampled until the requested number is reached. Besides the output CSV,
<out>_incoerenti.csv is written with the discarded patients.

Usage:
    python generate.py --model models/long --out out/synthetic.csv
    python generate.py --model models/standard --out out/synthetic.csv -n 5000 --sampling stochastic
"""

def draw(model, prep, n, sampling):
    """Campiona n righe nel formato in cui il modello è stato allenato."""
    with torch.no_grad():
        p_bin, x_real = model.decode_2_softplus(torch.randn(n, model.latent_dim))
    p_bin = pd.DataFrame(p_bin.numpy(), columns=model.bin_col_names)
    real = pd.DataFrame(x_real.numpy(), columns=model.real_col_names)
    real = real * pd.Series(prep["scales"])[model.real_col_names]

    state_dummies = [c for cols in prep["groups"].values() for c in cols]
    binary = p_bin.drop(columns=state_dummies)
    if sampling == "threshold":
        binary = (binary > 0.5).astype(int)
    else:
        binary = pd.DataFrame(torch.bernoulli(torch.tensor(binary.to_numpy())).numpy().astype(int),
                              columns=binary.columns)
    out = pd.concat([binary, real], axis=1)

    # Un solo stato per step (long form)
    for name, cols in prep["groups"].items():
        probs = torch.tensor(p_bin[cols].to_numpy())
        if sampling == "threshold":
            idx = probs.argmax(dim=1)
        else:
            idx = torch.multinomial(probs + 1e-12, 1).squeeze(1)
        labels = np.array([c.split(C.SEP)[-1] for c in cols])
        out[name] = labels[idx.numpy()]
    return out


def close_after_death(df):
    """Dopo uno stato assorbente gli step successivi sono solo padding (Censured, tempo 0)."""
    steps = len([c for c in df.columns if c.startswith(C.STATE_TAG)])
    absorbing = [s for s in C.STATES if C.TM.loc[s].sum() == 0]
    dead = pd.Series(False, index=df.index)
    for i in range(steps):
        df.loc[dead, C.STATE_TAG + str(i)] = "Censured"
        df.loc[dead, C.TIME_TAG + str(i)] = 0.0
        dead |= df[C.STATE_TAG + str(i)].isin(absorbing)
    return df


def generate(args):
    C.set_seed()
    model = load_VAE_from_path(args.model)
    model.eval()
    with open(os.path.join(args.model, "preprocessing.json")) as f:
        prep = json.load(f)
    mode = prep["mode"]                      # standard o long, letto dal modello
    n = args.n or prep["n_patients"]
    print(f"Modello: {args.model} ({mode})")

    if mode == "standard":
        data = draw(model, prep, n, args.sampling)[prep["columns"]]
        n_bad, ids = C.count_incoherent(data)
        rejected = [data.loc[ids]]
        print(f"Pazienti con sequenza di eventi incoerente: {n_bad}/{n}")
    else:
        parts, kept, drawn = [], 0, 0
        rejected = []
        while kept < n:
            batch = close_after_death(draw(model, prep, n, args.sampling))
            decoded, _ = C.long_to_normal(batch)
            parts.append(decoded)
            kept += len(decoded)
            drawn += n
            assert drawn < 50 * n, "Quasi tutti i pazienti generati sono irrealistici: controlla il training"

            cols = [c for c in batch.columns if c.startswith((C.TIME_TAG, C.STATE_TAG))]
            valid = batch[cols].apply(lambda r: C.ed.decode_single_patient(r, C.TM, C.TIME_TAG, C.STATE_TAG)["Is_realistic"], axis=1).to_numpy(bool)
            rejected.append(batch[~valid])

        print(f"Traiettorie irrealistiche scartate: {drawn - kept}/{drawn} ({100 * (drawn - kept) / drawn:.1f}%)")
        data = pd.concat(parts, ignore_index=True).iloc[:n][prep["columns"]]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data.to_csv(args.out, index_label=C.INDEX_COL)
    print(f"Salvati {len(data)} pazienti in {args.out}")

    bad = pd.concat(rejected, ignore_index=True)
    if mode == "standard":
        bad = bad[prep["columns"]]
    bad_file = os.path.splitext(args.out)[0] + "_incoerenti.csv"
    bad.to_csv(bad_file, index_label=C.INDEX_COL)
    print(f"Salvati {len(bad)} pazienti incoerenti in {bad_file}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="cartella del modello")
    p.add_argument("--out", required=True, help="file CSV di output")
    p.add_argument("-n", type=int, default=None, help="numero di pazienti")
    p.add_argument("--sampling", choices=["threshold", "stochastic"], default="threshold")
    generate(p.parse_args())
