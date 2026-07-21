import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
import os
import json
import Encode_decode_loing_form as ed
# Esempio di utilizzo della funzione set_seed

def vae_loss(recon_bin, recon_real, x_bin, x_real, mu, logvar):
    bce = F.binary_cross_entropy(input=recon_bin, target=x_bin, reduction='sum')
    mse = F.mse_loss(recon_real, x_real, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return bce + mse + kld

def load_VAE_from_path(path):
    """
    Carica un VAE da un percorso specificato
    Args:
        path (str): Percorso del file del modello
    Returns:
        model (VAE): Modello VAE caricato
    """
    assert os.path.exists(path+"/model_info.txt"), "Il percorso specificato non esiste"
    with open(path + "/model_info.txt", "r") as f:
        info = json.load(f) 
    model = VAE(input_dim_bin=info["input_dim_bin"],
                input_dim_real=info["input_dim_real"],
                hidden_dim=info["hidden_dim"],
                latent_dim=info["latent_dim"],
                additional_layer=info["additional_layer"],
                bin_col_names=info["bin_col_names"],
                real_col_names=info["real_col_names"])
    model.load_model(path)
    return model

#def vae_loss_additives(recon_bin, recon_real, x_bin, x_real, mu, logvar, additional_term = 0, additional_scale = 0.1):
#    """
#    Calcola la loss per il VAE
#    Args:
#        recon_bin (tensor): Output per le colonne binarie
#        recon_real (tensor): Output per le colonne real-valued
#        x_bin (tensor): Input per le colonne binarie
#        x_real (tensor): Input per le colonne real-valued
#        mu (tensor): Media del latent space
#        logvar (tensor): Log-varianza del latent space
#    """
#    bce = F.binary_cross_entropy(input=recon_bin, target=x_bin, reduction='sum')
#        # Binary Cross Entropy per le colonne binarie
#    mse = F.mse_loss(recon_real, x_real, reduction='sum')
#        # Mean Squared Error per le colonne reali
#    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
#        # Kullback-Leibler Divergence
#        #   Measure the difference between two probability distributions in the latent space
#    loss_base = bce + mse + kld
#    loss = loss_base + additional_term * additional_scale * loss_base
#    # loss_base:1 = additional_loss:additional_scale
#    # total_loss = loss_base + additional_loss
#    # total_loss = loss_base + additional_loss * additional_scale * normal_loss
#    return loss, loss_base

class TabularVAEDataset(Dataset):
    def __init__(self,
                 csv_file = None,
                 data = None,
                 index_col = 0,
                 real_cols = None,
                 useless_columns = None,
                 status_col = None,
                 keep_status = True):
        """
        Classe fatta apposta per gestire separatamente le colonne binarie e real-valued nel layer di input
        Args:
            csv_file (string): Path to the CSV file.
            real_cols (list): List of column names to be treated as real-valued data
        """
        # Load the CSV into a Pandas DataFrame
        if data is not None:
            assert isinstance(data, pd.DataFrame), "Il dataset deve essere un DataFrame"
            self.data = data
        elif csv_file is not None:
            assert os.path.exists(csv_file), "Il file specificato non esiste"
            self.data = pd.read_csv(csv_file, index_col=index_col)
        else:
            raise ValueError("Devi specificare un file CSV o un DataFrame")
        if useless_columns is not None:
            self.data = self.data.drop(columns=[c for c in useless_columns if c in self.data.columns])
        if status_col is not None:
            if keep_status:
                assert all([x in self.data.columns for x in status_col]), "Status columns not found in dataset"
            else:
                self.data = self.data.drop(columns=[c for c in status_col if c in self.data.columns])
        if real_cols is not None:
            assert all([x in self.data.columns for x in real_cols]), "Real columns not found in dataset, missing columns: " + str([x for x in real_cols if x not in self.data.columns])
            # Separate binary and real-valued data
            self.original_order_columns = list(self.data.columns)
            self.real_cols = real_cols
            self.bin_cols = [x for x in self.data.columns if x not in real_cols]
            self.real_data = self.data[real_cols].astype("float32").values
            self.binary_data = self.data[[x for x in self.data.columns if x not in real_cols]].astype('bool').values
        else:
            self.binary_data = self.data.astype('bool').values

    def __len__(self):
        # Return the number of rows in the dataset
        return len(self.data)

    def __getitem__(self, idx):
        # Return the sample at index `idx` as tensors
        #QUESTO METODO HA VARI PROBLEMI:
            #TRATTA TUTTI I DATI, ANCHE QUELLI BINARI, COME FLOAT32
        x_bin = torch.tensor(self.binary_data[idx], dtype=torch.float32)
        x_real = torch.tensor(self.real_data[idx], dtype=torch.float32)
        #x_bin_bool = torch.tensor(self.binary_data[idx], dtype=torch.bool)
            #A quanto pare non serve fare il cast a bool
            #Linput layer comunque lo dovrebbe trasformare in float32
            #Posso comunque calcolare al cross entropy con i floath32
        return x_bin, x_real

class VAE(nn.Module):
    def __init__(self,
                 input_dim_bin,
                 input_dim_real,
                 hidden_dim=128,
                 latent_dim=10,
                 additional_layer = True,
                 bin_col_names = None,
                 real_col_names = None):
        super(VAE, self).__init__()
        self.input_dim_bin = input_dim_bin
        self.input_dim_real = input_dim_real
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.additional_layer = additional_layer
        input_dim_total = input_dim_bin + input_dim_real
        self.bin_col_names = bin_col_names
        self.real_col_names = real_col_names
        self.trainin_info = None

        # Encoder: Unico layer nascosto condiviso per entrambi i tipi di variabile
        self.fc1 = nn.Linear(input_dim_total, hidden_dim)  # Hidden layer primo
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)       # Hidden layer aggiuntivo
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)     # Mu per latent space
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim) # Logvar per latent space
        # Decoder: Unico layer nascosto condiviso per entrambi i tipi di variabile
        self.fc_latent = nn.Linear(latent_dim, hidden_dim)
        self.fc_latent_2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc_out_bin = nn.Linear(hidden_dim, input_dim_bin)   # Output per variabili binarie
        self.fc_out_real = nn.Linear(hidden_dim, input_dim_real) # Output per variabili real-valued

    def save_model(self, path, overwrite=False):
        if os.path.exists(path) and not overwrite:
            raise FileExistsError("A file already exists at the specified path")
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), path + "/model.pth")
        model_info = {"input_dim_bin": self.input_dim_bin,
                       "input_dim_real": self.input_dim_real,
                       "hidden_dim": self.hidden_dim,
                       "latent_dim": self.latent_dim,
                       "additional_layer": self.additional_layer,
                       "bin_col_names": self.bin_col_names,
                       "real_col_names": self.real_col_names,
                       "NOTE": "IN QUESTA VERSIONE, LE COLONNE REALI POSSONO AVERE SOLO VALORI POSITIVI"}
        with open(path + "/model_info.txt", "w") as f:
            json.dump(model_info, f)
        if self.trainin_info is not None:
            with open(path + "/training_info.txt", "w") as f:
                json.dump(self.trainin_info, f)
    
    def load_model(self, path):
        with open(path + "/model_info.txt", "r") as f:
            model_info = json.load(f)
        # Assert per verificare la compatibilità della struttura
        assert self.input_dim_bin == model_info["input_dim_bin"], "input_dim_bin non compatibile, the model you are loading have input dim = " + str(model_info["input_dim_bin"])
        assert self.input_dim_real == model_info["input_dim_real"], "input_dim_real non compatibile, the model you are loading have input dim = " + str(model_info["input_dim_real"])
        assert self.hidden_dim == model_info["hidden_dim"], "hidden_dim non compatibile, the model you are loading have hidden dim = " + str(model_info["hidden_dim"])
        assert self.latent_dim == model_info["latent_dim"], "latent_dim non compatibile, the model you are loading have latent dim = " + str(model_info["latent_dim"])
        assert self.additional_layer == model_info["additional_layer"], "additional_layer non compatibile, the model you are loading have additional_layer = " + str(model_info["additional_layer"])
        if self.bin_col_names is not None:
            assert self.bin_col_names == model_info["bin_col_names"], "bin_col_names non compatibile, the model you are loading have bin_col_names = " + str(model_info["bin_col_names"])
        elif "bin_col_names" in model_info:
            self.bin_col_names = model_info["bin_col_names"]
        if self.real_col_names is not None:
            assert self.real_col_names == model_info["real_col_names"], "real_col_names non compatibile, the model you are loading have real_col_names = " + str(model_info["real_col_names"])
        elif "real_col_names" in model_info:
            self.real_col_names = model_info["real_col_names"]
        self.load_state_dict(torch.load(path + "/model.pth"))
        if os.path.exists(path + "/training_info.txt"):
            with open(path + "/training_info.txt", "r") as f:
                self.traininf_info = json.load(f)

    # Imposta il seed per tutte le operazioni casuali
    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def encode(self, x_bin, x_real):
        # Concatenazione delle colonne binarie e real-valued
        x = torch.cat((x_bin, x_real), dim=1)
        # Passaggio attraverso il layer nascosto condiviso
        h = F.relu(self.fc1(x))
        # Calcolo di mu e logvar per il latent space
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def encode_2(self, x_bin, x_real):
        # Concatenazione delle colonne binarie e real-valued
        x = torch.cat((x_bin, x_real), dim=1)
        # Passaggio attraverso il layer nascosto condiviso
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        # Calcolo di mu e logvar per il latent space
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        # Applica il trucco della riparametrizzazione
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        # Passaggio attraverso il layer nascosto condiviso
        h = F.relu(self.fc_latent(z))
        # Output per le colonne binarie (con Sigmoid)
        recon_bin = torch.sigmoid(self.fc_out_bin(h))
        # Output per le colonne real-valued (senza attivazione)
        recon_real = self.fc_out_real(h)
        return recon_bin, recon_real
    
#    def decode_2(self, z):
#        # Passaggio attraverso il layer nascosto condiviso
#        h = F.relu(self.fc_latent(z))
#        h = F.relu(self.fc_latent_2(h))
#        # Output per le colonne binarie (con Sigmoid)
#        recon_bin = torch.sigmoid(self.fc_out_bin(h))
#        # Output per le colonne real-valued (senza attivazione)
#        recon_real = self.fc_out_real(h)
#        return recon_bin, recon_real

    def decode_2_softplus(self, z):
        # Passaggio attraverso il layer nascosto condiviso
        h = F.relu(self.fc_latent(z))
        h = F.relu(self.fc_latent_2(h))
        # Output per le colonne binarie (con Sigmoid)
        recon_bin = torch.sigmoid(self.fc_out_bin(h))
        # Output per le colonne real-valued
        recon_real = self.fc_out_real(h)
        #con ReLU per garantire valori > 0
        recon_real_positive = F.softplus(recon_real)
        return recon_bin, recon_real_positive

    def forward(self, x_bin, x_real, add_layer = False):
        #Se non è stato fatto al momento dell'inizializzazione, stabilisce se aggiungere un layer addizionale una volta per tutte
        if self.additional_layer is None:
            self.additional_layer = add_layer
        # Codifica dei dati
        if self.additional_layer:
            mu, logvar = self.encode_2(x_bin, x_real)
        else:
            mu, logvar = self.encode(x_bin, x_real)
        # Riparametrizzazione per ottenere il vettore latente
        z = self.reparameterize(mu, logvar)
        # Decodifica del vettore latente
        if self.additional_layer:
            recon_bin, recon_real = self.decode_2_softplus(z)
        else:
            recon_bin, recon_real = self.decode(z)
        return recon_bin, recon_real, mu, logvar
    
    def sample(self, num_samples=1, filename=None, columns_order=None, long_format=False, tm=None):
        # Genera campioni dal modello
        recon_data = None
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim)
            if self.additional_layer:
                recon_bin, recon_real = self.decode_2_softplus(z)
            else:
                recon_bin, recon_real = self.decode(z)
            recon_bin = recon_bin > 0.5
            recon_bin = pd.DataFrame(recon_bin.numpy()).astype(int)
            recon_real = pd.DataFrame(recon_real.numpy())
            recon_data = pd.concat([recon_bin, recon_real], axis=1)
            if self.bin_col_names is not None and self.real_col_names is not None:
                recon_data.columns = self.bin_col_names + self.real_col_names
                if columns_order is not None:
                    assert all([x in recon_data.columns for x in columns_order]), "Some of the specified columns are not present in the dataset"
                    recon_data = recon_data[columns_order]
        if long_format:
            RD = recon_data.copy()
            assert tm is not None, "Per il formato lungo è necessario fornire la matrice di transizione"
            for i in range(0,4):
                RD = ed.decode_dummies(RD, "Arrival_state_"+str(i))
            decoded_data = ed.decode(RD, tm)
            print(f"Decoding the patient trajectories, we discarded {len(recon_data)-len(decoded_data)} patients")
            recon_data = decoded_data
        if filename is not None:
            recon_data.to_csv(filename, index=False)
        return recon_data