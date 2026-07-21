import json
import random
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from VAE_2 import TabularVAEDataset, VAE, vae_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_vae(
    data_path: str,
    metadata_path: str,
    output_path: str,
    model = None,
    batch_size: int = 64,
    num_epochs: int = 10000,
    hidden_dim: int = 128,
    latent_dim: int = 16,
    additional_layer: bool = True,
    learning_rate: float = 1e-3,
    num_synthetic: int = 10000,
    seed: Optional[int] = None,
    analysis_domains: List[str] = ["genomic", "cytogenetic", "time_interval", "censuring"],
    time_interval_replace_value: float = 0.01,
    time_interval_scale: float = 1, #365.25,
    dummy_prefix_sep: str = "_|_",
    fill_missing_columns_value: str = "Not yet implemented",
    save_model_path: Optional[str] = None,
    log_interval: int = 100,
    plot_loss: bool = True,
) -> Tuple[pd.DataFrame, VAE, List[float]]:
    """Train a VAE on tabular data and generate synthetic samples.

    Args:
        data_path: Path to the training CSV file.
        metadata_path: Path to the metadata JSON file.
        output_path: Path where the synthetic CSV will be saved.
        batch_size: Batch size used for training.
        num_epochs: Number of training epochs.
        hidden_dim: VAE hidden layer dimension.
        latent_dim: VAE latent dimension.
        additional_layer: Whether to use the additional VAE layer.
        learning_rate: Optimizer learning rate.
        num_synthetic: Number of synthetic rows to sample.
        seed: Random seed for reproducibility.
        analysis_domains: Metadata domains to keep for training.
        time_interval_replace_value: Value to replace -1 in time intervals.
        time_interval_scale: Scale factor for time intervals to convert to years.
        dummy_prefix_sep: Separator used by pandas.get_dummies.
        fill_missing_columns_value: Value for columns excluded from training.
        save_model_path: Optional path to save the trained VAE model.
        log_interval: Number of epochs between status prints.
        plot_loss: Whether to show a loss history plot.

    Returns:
        A tuple containing the synthetic DataFrame, the trained model, and the loss history list.
    """

    if seed is not None:
        set_seed(seed)

    data_df = pd.read_csv(data_path)
    original_columns = data_df.columns.tolist()

    with open(metadata_path, "r") as metadata_file:
        metadata = json.load(metadata_file)

    col_types = {v["name"]: v["analysis_domain"] for v in metadata["variables"]}
    selected_columns = [
        col for col, col_type in col_types.items() if col_type in analysis_domains and col in data_df.columns
    ]
    data_df = data_df[selected_columns].copy()

    genomic_columns = [col for col in selected_columns if col_types[col] == "genomic"]
    cytogenetic_columns = [col for col in selected_columns if col_types[col] == "cytogenetic"]

    #Se ci sono delle colonne genomiche che hanno più di due categorie (len(categories) > 2), allora le trasformo in dummy variables.
    # Se invece hanno solo due categorie, le lascio così come sono (0/1).
    for col in genomic_columns + cytogenetic_columns:
        if data_df[col].nunique() > 2:
            data_df = pd.get_dummies(data_df, columns=[col], prefix_sep=dummy_prefix_sep)
        else:
            data_df[col] = data_df[col].astype(int)
    
    dummy_columns = [col for col in data_df.columns if dummy_prefix_sep in col]
    data_df[dummy_columns] = data_df[dummy_columns].astype(int)

    for col in selected_columns:
        if col_types[col] == "time_interval":
            data_df[col] = data_df[col].replace(-1, time_interval_replace_value)
            data_df[col] = data_df[col] / time_interval_scale

    real_cols = [col for col in selected_columns if col_types[col] == "time_interval"]

    data_for_vae = TabularVAEDataset(data=data_df, real_cols=real_cols)
    data_loader = DataLoader(data_for_vae, batch_size=batch_size, shuffle=True)

    if model is None:
        model = VAE(
            input_dim_bin=len(data_for_vae.bin_cols),
            input_dim_real=len(data_for_vae.real_cols),
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            additional_layer=additional_layer,
            bin_col_names=data_for_vae.bin_cols,
            real_col_names=data_for_vae.real_cols,
        )

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model.train()

    loss_history: List[float] = []
    for epoch in range(num_epochs):
        epoch_losses: List[float] = []
        if epoch % log_interval == 0:
            print(f"Epoch {epoch}/{num_epochs}")

        for x_bin, x_real in data_loader:
            optimizer.zero_grad()
            recon_bin, recon_real, mu, logvar = model(x_bin, x_real, add_layer=additional_layer)
            loss = vae_loss(
                recon_bin=recon_bin,
                recon_real=recon_real,
                x_bin=x_bin,
                x_real=x_real,
                mu=mu,
                logvar=logvar,
            )
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        if epoch % log_interval == 0:
            epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            loss_history.append(epoch_loss)
            print(f"Loss: {epoch_loss}")

    model.eval()

    if save_model_path is not None:
        model.save_model(save_model_path)
        
    
    synthetic_df = model.sample(num_samples=num_synthetic, columns_order=data_for_vae.original_order_columns)

    for col in selected_columns:
        if col_types[col] == "genomic" or col_types[col] == "cytogenetic":
            dummy_cols = [c for c in synthetic_df.columns if c.startswith(col + dummy_prefix_sep)]
            if len(dummy_cols)>2:
                synthetic_df[col] = synthetic_df[dummy_cols].idxmax(axis=1).str.replace(col + dummy_prefix_sep, "", regex=False)
                synthetic_df.drop(columns=dummy_cols, inplace=True)

        if col_types[col] == "time_interval":
            synthetic_df[col] = synthetic_df[col] * time_interval_scale
            synthetic_df[col] = synthetic_df[col].apply(lambda x: -1 if x < 0.02 else x)

    for col in original_columns:
        if col not in synthetic_df.columns:
            synthetic_df[col] = fill_missing_columns_value
    synthetic_df = synthetic_df[original_columns]

    synthetic_df.to_csv(output_path, index=False)

    if plot_loss:
        plt.plot(loss_history)
        plt.xlabel(f"Epochs (x{log_interval})")
        plt.ylabel("Loss")
        plt.title("VAE Loss History")
        plt.show()

    return synthetic_df, model, loss_history


if __name__ == "__main__":
    train_vae(
        data_path="Data/Real_Data/Cyto_Gen_Clinic_Survs.csv",
        metadata_path="Data/Real_Data/meta_Cyto_Gen_Clinic_Survs.json",
        output_path="Data/Synthetic_Data/Synthetic_Data_VAE.csv",
        save_model_path="Models/prova",
        batch_size=64,
        num_epochs=100,
        hidden_dim=128,
        latent_dim=16,
        additional_layer=True,
        learning_rate=1e-3,
        num_synthetic=10000,
        seed=None,
        plot_loss=True,
    )
