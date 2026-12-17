"""Configurazione e funzioni condivise da train.py e generate.py."""
import numpy as np
import pandas as pd
import torch

import Encode_decode_STE as ed
from VAE import VAE
"""
common.py
=========
Configuration and functions shared by train.py and generate.py.

Contains:
  - the dataset configuration (DATA_PATH, DROP_COLS, REAL_COLS), to be edited here;
  - the multistate transition matrix (STATES, TM) and the time/status column names;
  - set_seed: fixes the seed (420) for all sources of randomness;
  - load_data: loads the CSV and checks columns, NaNs, 0/1 values and positivity;
  - to_long / long_to_normal: conversion between normal format and long form
    (with state dummies), including a round-trip check;
  - count_incoherent: counts patients whose sequence of events violates TM.
"""


# =====================================================================
# CONFIGURATION
# =====================================================================
DATA_PATH = "Data/Real_Data/Cyto_Gen_Clinic_Survs.csv"
INDEX_COL = "Patient_ID"

# Excluded columns from multistate model generation (we exclude OS overall surival aswell in this case)
DROP_COLS = ["OS", "OS_stat", "ahd", "perf_status", "bm_blasts", "secondary", "wbc", "hb", "plt", "gender", "age", "eln_2017_favorable", "eln_2017_intermediate", "eln_2017_adverse", "molecular_classification", "NEW_favorable", "NEW_intermediate", "NEW_adverse"]

# No OS
REAL_COLS = ["CR_stat","CR","Relapse_stat","Relapse","Death_in_CR","Death_in_Relapse","Death_without"]   # es. ["AGE", "BM_BLAST", "WBC"]
# =====================================================================

SEED = 420

STATES = ["Diagnosed", "CR", "Relapse", "Death_without", "Death_in_CR", "Death_in_Relapse"]
TM = pd.DataFrame([[0, 1, 0, 1, 0, 0],
                   [0, 0, 1, 0, 1, 0],
                   [0, 0, 0, 0, 0, 1],
                   [0, 0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0, 0]], columns=STATES, index=STATES)
TIME_COLS = ["CR","Relapse","Death_in_CR","Death_in_Relapse","Death_without"]
STAT_COLS = [s + "_stat" for s in TIME_COLS]
TIME_TAG, STATE_TAG, SEP = "Time_", "Arrival_state_", "___"


def set_seed(seed=SEED):
    VAE.set_seed(None, seed)  # il metodo non usa self: va chiamato PRIMA di creare il modello


def load_data(path):
    data = pd.read_csv(path, index_col=INDEX_COL)
    missing = [c for c in DROP_COLS + REAL_COLS if c not in data.columns]
    if missing:
        print(f"ATTENZIONE: colonne non presenti nel dataset: {missing}")
    data = data.drop(columns=DROP_COLS, errors="ignore")

    absent = [c for c in REAL_COLS + TIME_COLS + STAT_COLS if c not in data.columns]
    assert not absent, f"Colonne mancanti: {absent}"
    nan_cols = data.columns[data.isna().any()].tolist()
    assert not nan_cols, f"Valori mancanti in: {nan_cols}"

    real = list(dict.fromkeys(REAL_COLS + TIME_COLS))
    not_binary = [c for c in data.columns if c not in real and not data[c].isin([0, 1]).all()]
    assert not not_binary, f"Colonne non 0/1: vanno in REAL_COLS o DROP_COLS: {not_binary}"
    negative = [c for c in real if (data[c].astype(float) < 0).any()]
    assert not negative, f"Valori negativi (il VAE genera solo positivi): {negative}"
    return data


def check_roundtrip(data, decoded):
    """Controlla che encode + decode restituisca il dataset di partenza."""
    assert len(decoded) == len(data), "Il round trip long form ha perso dei pazienti"
    cols = TIME_COLS + STAT_COLS
    diff = np.abs(data[cols].to_numpy(float) - decoded[cols].to_numpy(float)) > 1e-6
    if diff.any():
        print(f"ATTENZIONE: il round trip long form modifica {diff.any(axis=1).sum()} pazienti. "
              f"Valori diversi per colonna: { {c: int(n) for c, n in zip(cols, diff.sum(axis=0)) if n} }")


def to_long(data):
    """Long form + dummy degli stati. Restituisce (dati, gruppi di dummy, colonne reali)."""
    assert not [c for c in data.columns if TIME_TAG in c or STATE_TAG in c], "Nomi di colonna riservati"
    encoded = ed.encode(data, TM)
    check_roundtrip(data, long_to_normal(encoded.reset_index(drop=True))[0])

    state_cols = [c for c in encoded.columns if STATE_TAG in c]
    long = pd.get_dummies(encoded, columns=state_cols, prefix=state_cols, prefix_sep=SEP, dtype=int)
    groups = {s: [c for c in long.columns if c.startswith(s + SEP)] for s in state_cols}
    real = [c for c in long.columns if c.startswith(TIME_TAG)]
    return long, groups, list(dict.fromkeys(real))


def long_to_normal(encoded):
    """ed.decode, protetto dal caso in cui nessun paziente sia censurato.
    encoded deve avere indice 0..n-1. Restituisce (dati realistici, n. scartati)."""
    dummy = encoded.iloc[[0]].copy()          # paziente fittizio censurato, tolto subito dopo
    dummy[STATE_TAG + "0"] = "Censured"
    full = pd.concat([encoded, dummy], ignore_index=True)
    decoded = ed.decode(full, TM).iloc[:-1].copy()
    decoded[TIME_COLS] = decoded[TIME_COLS].astype(float)
    decoded[STAT_COLS] = decoded[STAT_COLS].astype(int)
    return decoded, len(encoded) - len(decoded)


def count_incoherent(data):
    """Pazienti la cui sequenza di eventi (in ordine di tempo) viola la matrice di transizione."""
    n = 0
    ids = []
    for i, row in data.iterrows():
        events = sorted((s for s in TIME_COLS if row[s + "_stat"] == 1), key=lambda s: row[s])
        path = ["Diagnosed"] + events
        if any(TM.loc[a, b] != 1 for a, b in zip(path, path[1:])):
            n += 1
            ids.append(i)
    return n, ids
