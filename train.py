import argparse
import copy
import json
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

import common as C
from VAE import VAE, TabularVAEDataset, vae_loss

"""
train.py
========
Trains the VAE on normal (standard) or long-form data.

For each mode it saves in <out>/<mode>/: model.pth, model_info.txt, training_info.txt
and preprocessing.json (mode, dummy groups, original columns, number of patients),
all needed by generate.py.

Usage:
    python train.py --data <csv>                 (trains both)
    python train.py --data <csv> --mode long
Options: --out, --epochs, --batch-size, --lr, --hidden-dim, --latent-dim
"""

def run_epoch(model, loader, optimizer=None):
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for x_bin, x_real in loader:
            recon_bin, recon_real, mu, logvar = model(x_bin, x_real)
            loss = vae_loss(recon_bin, recon_real, x_bin, x_real, mu, logvar)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item()
    return total / len(loader.dataset)

def train(mode, args):
    print(f"\n=== Modello: {mode} ===")
    C.set_seed()
    data = C.load_data(args.data)
    original_columns = list(data.columns)

    if mode == "long":
        table, groups, real_cols = C.to_long(data)
        print(real_cols)
        print(table.columns)
        print(groups)
    else:
        table, groups = data.copy(), {}
        real_cols = list(dict.fromkeys(C.REAL_COLS + C.TIME_COLS))
    scales = pd.Series(1.0, index=real_cols)

    dataset = TabularVAEDataset(data=table, real_cols=real_cols)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = VAE(input_dim_bin=len(dataset.bin_cols), input_dim_real=len(real_cols),
                hidden_dim=args.hidden_dim, latent_dim=args.latent_dim, additional_layer=True,
                bin_col_names=dataset.bin_cols, real_col_names=real_cols)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer)
        history.append({"epoch": epoch, "train": tr})
        if epoch % 20 == 0 or epoch == 1:
            print(f"epoca {epoch:4d}  train {tr:.3f}")

    path = f"{args.out}/{mode}"
    model.trainin_info = {**vars(args), "mode": mode, "seed": C.SEED, "history": history}
    model.save_model(path, overwrite=True)
    with open(path + "/preprocessing.json", "w") as f:
        json.dump({"mode": mode, "scales": scales.to_dict(), "groups": groups,
                   "columns": original_columns, "n_patients": len(data)}, f, indent=2)
    print(f"Modello salvato in {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["standard", "long", "both"], default="both")
    p.add_argument("--out", default="models")
    p.add_argument("--epochs", type=int, default=50000)
    #p.add_argument("--patience", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--latent-dim", type=int, default=16)
    p.add_argument("--data", required=True, help="percorso del file CSV")
    #p.add_argument("--val-fraction", type=float, default=0.15)
    args = p.parse_args()
    for mode in (["standard", "long"] if args.mode == "both" else [args.mode]):
        train(mode, args)
