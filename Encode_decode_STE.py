#%%
import pandas as pd
import numpy as np

"""
Encode_decode_STE.py
====================
Conversion of multistate survival trajectories between two formats.

  - normal format: one time column and one status column (X_stat) per event;
  - long form: one row per patient with successive Time_i / Arrival_state_i steps,
    where Time_i is the time elapsed since the previous state and "Censured" acts as padding.

Main functions:
  - encode / encode_single_patient: normal -> long form (checks the transition matrix);
  - decode / decode_single_patient: long form -> normal; trajectories incompatible
    with the matrix are flagged as unrealistic and (by default) dropped;
  - decode_dummies: rebuilds a categorical column from 0/1 dummies.

When run as a script, it performs a round-trip test on Data/Real_Data/Cyto_Gen_Clinic_Survs.csv.
"""

def encode_single_patient(patient_surv_data, transition_matrix):
    states = list(transition_matrix.columns)
    time_col = list(transition_matrix.columns)[1:] #Escludo il primo stato
    state_col = [x + "_stat" for x in time_col]
    t_s = [{"Time_col": time_col[i],
                "Time_val": patient_surv_data[time_col[i]],
                "Censure_col":state_col[i],
                "Censure_val": patient_surv_data[state_col[i]]} for i in range(len(time_col))]
    t_s.sort(key = lambda x : x["Censure_val"], reverse = True) #Metto prima tutti gli 1
    t_s.sort(key = lambda x : x["Time_val"]) #Così sono sicuro che dopo uno stato censurato non ci siano più stati non censurati
    Long_survival = []
    time_previous_state = 0
    patient = np.array([1,0,0,0,0,0])
    tm = transition_matrix.to_numpy()
    for transition in t_s:
        time = transition["Time_val"] - time_previous_state
        time_previous_state = transition["Time_val"]
        if transition["Censure_val"] == 0:
            Long_survival.append({"Time": time, "Arrival_state": "Censured"})
            break
        else:
            possible_states = np.dot(patient, tm)
            possible_states = [states[i] for i in range(len(possible_states)) if possible_states[i] == 1] 
            assert transition["Time_col"] in possible_states, "Errore: transizione sta violando la matrice di transizione"
            Long_survival.append({"Time": time, "Arrival_state": transition["Time_col"]})
        patient = np.array([0 if x != transition["Time_col"] else 1 for x in states])
    visited_states = [x["Arrival_state"] for x in Long_survival]
    assert all([x["Censure_val"] == 0 for x in t_s if x["Time_col"] not in visited_states]), "Per qualche strana ragione alcuni stati censurati non sono stati inclusi!"
    return Long_survival

def decode_single_patient(patient_surv_data, transition_matrix, time_tag, state_tag, verbose = False):
    trajectory = dict(patient_surv_data)
    times = sorted([x for x in trajectory.keys() if time_tag in x])
    states = sorted([x for x in trajectory.keys() if state_tag in x])
    assert len(times) == len(states), "Errore: il numero di tempi e stati non corrisponde"
    assert all([time_tag + str(i) in trajectory for i in range(len(times))]), "Errore: mancano dei tempi"
    assert all([state_tag + str(i) in trajectory for i in range(len(states))]), "Errore: mancano dei stati"
    t_s = zip(times, states)
    patient_in_norm_format = {"Is_realistic": True}
    previous_time = 0
    tm = transition_matrix.to_numpy()
    patient = np.array([1,0,0,0,0,0])
    for time, state in t_s:
        if trajectory[state] == "Censured":
            patient_in_norm_format["Follow_up_to"] = trajectory[time] + previous_time
            break
        else:
            possible_states = np.dot(patient, tm)
            possible_states = [x for i,x in enumerate(transition_matrix.columns) if possible_states[i] == 1]
            if trajectory[state] not in possible_states:
                if verbose:
                    print(trajectory)
                    print("Questo paziente non è realistico")
                patient_in_norm_format["Is_realistic"] = False
                break
            patient_in_norm_format[trajectory[state]] = trajectory[time] + previous_time
            previous_time = trajectory[time] + previous_time
            patient_in_norm_format[trajectory[state]+"_stat"] = 1
            patient = np.array([0 if x != trajectory[state] else 1 for x in transition_matrix.columns])
    return patient_in_norm_format

def encode(data, transition_matrix, time_tag = "Time_", state_tag = "Arrival_state_"):
    assert transition_matrix.shape[0] == transition_matrix.shape[1]
    assert transition_matrix.columns.all() == transition_matrix.index.all()
    time_col = list(transition_matrix.columns)[1:] #Escludo il primo stato
    state_col = [x + "_stat" for x in time_col]
    assert all([x in data.columns for x in time_col]), "Mancano delle colonne del tempo"
    assert all([x in data.columns for x in state_col]), "Mancano delle colonne di stato (Devono essere in formato 'nome_colonna_tempo' + '_stat')"
    feature_columns = [x for x in data.columns if x not in time_col + state_col]
    feature_data = data[feature_columns].copy()
    #Costruisco i tempi di transizione in formato long
    surv_in_long_format = data[time_col + state_col].copy()
    surv_in_long_format = surv_in_long_format.apply(lambda row : encode_single_patient(row, transition_matrix), axis=1)
    max_transitions = max([len(x) for x in surv_in_long_format])
    encoded = []
    for patient_trajectory in surv_in_long_format:
        if len(patient_trajectory) < max_transitions:
            #Aggiungo 0 di tempo se il paziente è censurato
            patient_trajectory.extend([{"Time": 0, "Arrival_state": "Censured"} for _ in range(max_transitions - len(patient_trajectory))])
        patient_trajectory_encoded = {}
        for i, transition in enumerate(patient_trajectory):
            patient_trajectory_encoded[time_tag + str(i)] = transition["Time"]
            patient_trajectory_encoded[state_tag + str(i)] = transition["Arrival_state"]
        encoded.append(patient_trajectory_encoded)
    encoded = pd.DataFrame(encoded)
    encoded.index = data.index
    encoded = pd.concat([feature_data, encoded], axis = 1)
    return encoded

def decode(data, transition_matrix, time_tag = "Time_", state_tag = "Arrival_state_", drop_non_realistic = True):
    time_col_from_matrix = list(transition_matrix.columns)[1:] #Escludo il primo stato: diagnosed
    state_col_from_matrix = [x + "_stat" for x in time_col_from_matrix]
    assert transition_matrix.shape[0] == transition_matrix.shape[1]
    assert transition_matrix.columns.all() == transition_matrix.index.all()
    time_col_long = [x for x in data.columns if time_tag in x]
    state_col_long = [x for x in data.columns if state_tag in x]
    feature_columns = [x for x in data.columns if x not in time_col_long + state_col_long]
    feature_data = data[feature_columns].copy()
    #Costruisco i tempi di transizione in formato normale
    surv_in_norm_format = data[time_col_long + state_col_long].copy()
    surv_in_norm_format = surv_in_norm_format.apply(lambda row : decode_single_patient(row, transition_matrix, time_tag, state_tag), axis=1)
    surv_in_norm_format = pd.DataFrame(surv_in_norm_format.tolist())
    #Può essere che non ci siano tutte le colonne di stato e tempo, quindi le aggiungo
    for col in time_col_from_matrix:
        if col not in surv_in_norm_format.columns:
            surv_in_norm_format[col] = None
    for col in state_col_from_matrix:
        if col not in surv_in_norm_format.columns:
            surv_in_norm_format[col] = None
    times_in_norm_format = surv_in_norm_format[time_col_from_matrix + ["Follow_up_to"]].copy()
    times_in_norm_format = times_in_norm_format.apply(lambda row : row.fillna(max(row.fillna(0))), axis=1) #In questa riga si realizza il ruolo della colonna "Follow_up_to". Se questa ha un valore più alto delle altre con valore specifico, tutte le altre colonne censurare prenderanno quel valore
    times_in_norm_format.drop(columns = "Follow_up_to", inplace = True)
    status_in_norm_format = surv_in_norm_format[state_col_from_matrix].copy()
    status_in_norm_format = status_in_norm_format.apply(lambda row : row.fillna(0), axis=1)
    times_in_norm_format.index = status_in_norm_format.index = data.index
    r = pd.concat([feature_data, times_in_norm_format, status_in_norm_format], axis = 1)
    if drop_non_realistic:
        r = pd.concat([r, surv_in_norm_format["Is_realistic"]], axis = 1)
        r = r[r["Is_realistic"] == True]
        r.reset_index(drop=True, inplace=True)
        r.drop(columns = "Is_realistic", inplace = True)
    return r

def decode_dummies(data, dummies_common_tag= "Arrival_state_0", separator_dummies_value = "___"):
    """Tutte le dummie variables che creo hanno "Arrival_state_" come prefisso
    Dopo "Arrival_state_" c'è un numero che distingue le colonne originariamente codificate
    Dopo "__" c'è il valore della variabile codificato dalla dummy col.
    """
    _data = data.copy()
    dummyes = [x for x in _data.columns if dummies_common_tag in x]  
    assert len(dummyes) > 0, "Non ci sono dummies da decodificare"
    #Controllo che le dummyes col abbiano solo valori 0 o 1
    if not all(_data[dummyes].isin([0, 1])): raise ValueError(f"Colonna {dummyes} non contiene solo 0 e 1")
    _data = _data[_data[dummyes].sum(axis=1) == 1]
    #Rifare gli indici
    _data.reset_index(drop=True, inplace=True)
    #per_ogni riga, trova la colonna con il valore massimo e prendi il nome della colonna
    new_col = _data[dummyes].idxmax(axis=1).apply(lambda x : x.split("___")[-1])
    _data.drop(columns = dummyes, inplace = True)
    _data[dummies_common_tag] = new_col
    return _data

#CODE for testing the functions
#%%
if __name__ == "__main__":
    transition_matrix_example = [[0,1,0,1,0,0],
                                 [0,0,1,0,1,0],
                                 [0,0,0,0,0,1],
                                 [0,0,0,0,0,0],
                                 [0,0,0,0,0,0],
                                 [0,0,0,0,0,0]]
    State_names = ["Diagnosed", "CR", "Relapse","Death_without", "Death_in_CR", "Death_in_Relapse"]
    transition_matrix_example = pd.DataFrame(transition_matrix_example, columns=State_names, index=State_names)


    data = pd.read_csv("Data/Real_Data/Cyto_Gen_Clinic_Survs.csv", index_col="Patient_ID")
    data = data.drop(columns = ["OS", "OS_stat"])
    data_encoded = encode(data, transition_matrix_example)
    data_decoded = decode(data_encoded, transition_matrix_example)

    #Controllo di ottenere un database uguale a quello originale dopo averlo codificato e decodificato
    df1_sorted = data.drop(columns=["molecular_classification"]).sort_index(axis=1)
    df2_sorted = data_decoded.sort_index(axis=1)
    #Assicuro che non ci sono nan nei database
    assert df1_sorted.isna().sum().sum() == 0, "Nel primo DataFrame ci sono dei valori mancanti"
    assert df2_sorted.isna().sum().sum() == 0, "Nel secondo DataFrame ci sono dei valori mancanti"
    #Controllo che i due dataframe siano uguali con una tolleranza di 1e-6
    for col in df1_sorted.columns:
        for idx in df1_sorted.index:
            if float(df1_sorted.at[idx, col]) - float(df2_sorted.at[idx, col]) > 1e-6:
                    print(f"Valore diverso trovato in colonna '{col}', riga '{idx}': {df1_sorted.at[idx, col]} != {df2_sorted.at[idx, col]}")
    #%%
    #Dai dati codificati in longform creo i dummies così posso darli al vae
    cc = [x for x in data_encoded.columns if "Arrival_state_" in x]
    data_encoded_with_dummies = pd.get_dummies(data_encoded, columns=cc, prefix = cc, drop_first=False, prefix_sep="___")
    cc = [x for x in data_encoded_with_dummies.columns if "Arrival_state_" in x]
    data_encoded_with_dummies[cc] = data_encoded_with_dummies[cc].astype(int)

# %%
