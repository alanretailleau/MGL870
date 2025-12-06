import pandas as pd
import numpy as np
import os
from utils import save_plot, plot_correlation_heatmap

# Configuration des chemins
PARSED_DIR = 'experiments/metrics'
DATA_DIR = 'data'
OUTPUT_METRICS = 'experiments/metrics'

def process_hdfs():
    """
    Traitement des logs HDFS pour la création de features (Feature Engineering).
    
    Étapes :
    1. Chargement des logs structurés (résultat du parsing).
    2. Extraction du `block_id` (identifiant de session) et du timestamp.
    3. Regroupement par `block_id` :
       - Comptage des occurrences de chaque type d'événement (Bag of Events).
       - Récupération du timestamp de début de session.
    4. Fusion avec les étiquettes d'anomalies (Ground Truth).
    5. Tri temporel strict : Essentiel pour éviter le Data Leakage temporel lors du split Train/Test.
    6. Sauvegarde des matrices X (features) et y (labels).
    """
    print("Traitement des features HDFS...")
    parsed_file = os.path.join(PARSED_DIR, 'HDFS', 'HDFS.log_structured.csv')
    if not os.path.exists(parsed_file):
        print(f"Erreur: Fichier {parsed_file} introuvable.")
        return

    df = pd.read_csv(parsed_file)
    
    # Extraction du block_id depuis le contenu du log
    df['block_id'] = df['Content'].str.extract(r'(blk_-?\d+)')
    
    # Parsing Date et Time pour le tri temporel
    # Format Date: 081109 (YYMMDD), Time: 203518 (HHMMSS)
    # Attention: pandas lit souvent ces colonnes comme des int, perdant le 0 initial.
    # Il faut padder avec des 0 pour avoir 6 chiffres.
    df['datetime'] = pd.to_datetime(
        df['Date'].astype(str).str.zfill(6) + df['Time'].astype(str).str.zfill(6), 
        format='%y%m%d%H%M%S'
    )
    
    # Chargement des labels (Vérité Terrain)
    label_file = os.path.join(DATA_DIR, 'HDFS_v1', 'preprocessed', 'anomaly_label.csv')
    if not os.path.exists(label_file):
        print(f"Erreur: Fichier {label_file} introuvable.")
        return
    
    label_df = pd.read_csv(label_file)
    
    # Construction de la matrice d'événements et récupération du timestamp min par bloc
    # On groupe par block_id pour obtenir un vecteur par session
    grouped = df.groupby('block_id')
    event_count = grouped['EventId'].value_counts().unstack(fill_value=0)
    block_times = grouped['datetime'].min()
    
    # Fusion avec les labels et le timestamp
    features = event_count.merge(label_df, left_index=True, right_on='BlockId', how='inner')
    features = features.merge(block_times.rename('start_time'), left_on='BlockId', right_index=True)
    
    # TRI TEMPOREL STRICT (Anti-Leakage)
    # On trie les données par ordre chronologique avant toute séparation.
    features = features.sort_values('start_time')
    
    # Séparation X et y
    y = features['Label'].apply(lambda x: 1 if x == 'Anomaly' else 0)
    
    # On garde uniquement les features (events)
    # On supprime BlockId (pour éviter que le modèle apprenne des IDs), Label et start_time
    X = features.drop(columns=['BlockId', 'Label', 'start_time'])
    
    # Sauvegarde des matrices brutes
    X.to_csv(os.path.join(OUTPUT_METRICS, 'hdfs_X.csv'), index=False)
    y.to_csv(os.path.join(OUTPUT_METRICS, 'hdfs_y.csv'), index=False)
    print("Features HDFS sauvegardées (Triées chronologiquement).")

def process_bgl():
    """
    Traitement des logs BGL pour la création de features.
    
    Contrairement à HDFS qui est basé sur des sessions (BlockId), BGL est un flux continu.
    Nous utilisons donc une approche par fenêtre glissante (Sliding Window).
    
    Étapes :
    1. Chargement des logs structurés.
    2. Conversion du timestamp.
    3. Création de fenêtres glissantes :
       - Taille de fenêtre : 30 minutes.
       - Pas (Step) : 1 minute (Haute résolution).
    4. Comptage des événements par fenêtre.
    5. Étiquetage : Une fenêtre est anormale si elle contient au moins un log anormal.
    6. Sauvegarde des matrices X et y.
    """
    print("Traitement des features BGL...")
    parsed_file = os.path.join(PARSED_DIR, 'BGL', 'BGL.log_structured.csv')
    if not os.path.exists(parsed_file):
        print(f"Erreur: Fichier {parsed_file} introuvable.")
        return

    df = pd.read_csv(parsed_file)
    
    # Conversion timestamp (Format Unix Epoch)
    df['datetime'] = pd.to_datetime(df['Timestamp'], unit='s')
    df = df.sort_values('datetime')
    
    # Paramètres fenêtre glissante
    window_size = pd.Timedelta(minutes=30)
    step = pd.Timedelta(minutes=1) # Augmentation de la résolution (1 min au lieu de 5 min)
    
    start_time = df['datetime'].min()
    end_time = df['datetime'].max()
    
    windows_X = []
    windows_y = []
    
    # Liste de tous les EventId possibles pour aligner les colonnes
    all_event_ids = sorted(df['EventId'].unique())
    event_to_idx = {eid: i for i, eid in enumerate(all_event_ids)}
    
    # Optimisation : Utilisation de searchsorted pour trouver les indices rapidement
    times = df['datetime'].values
    current_start = start_time
    
    print("Génération des fenêtres glissantes BGL (peut prendre du temps)...")
    
    # On génère les temps de début de fenêtre
    window_starts = []
    t = start_time
    while t < end_time:
        window_starts.append(t)
        t += step
        
    # Pour chaque fenêtre
    for start in window_starts:
        end = start + window_size
        
        # Trouver les indices dans le dataframe trié
        # searchsorted travaille sur des numpy arrays, il faut convertir les timestamps pandas
        start_ts = np.datetime64(start)
        end_ts = np.datetime64(end)
        
        idx_start = np.searchsorted(times, start_ts)
        idx_end = np.searchsorted(times, end_ts)
        
        if idx_start == idx_end:
            continue # Fenêtre vide, on l'ignore
            
        subset = df.iloc[idx_start:idx_end]
        
        # Comptage des événements dans la fenêtre
        counts = np.zeros(len(all_event_ids), dtype=int)
        events, event_counts = np.unique(subset['EventId'], return_counts=True)
        
        for ev, ct in zip(events, event_counts):
            if ev in event_to_idx:
                counts[event_to_idx[ev]] = ct
        
        # Label : Si au moins un label != '-' (Normal), alors la fenêtre est anormale
        is_anomaly = (subset['Label'] != '-').any()
        
        windows_X.append(counts)
        windows_y.append(1 if is_anomaly else 0)
        
    X = pd.DataFrame(windows_X, columns=all_event_ids)
    y = pd.Series(windows_y, name='label')
    
    # Sauvegarde
    X.to_csv(os.path.join(OUTPUT_METRICS, 'bgl_X.csv'), index=False)
    y.to_csv(os.path.join(OUTPUT_METRICS, 'bgl_y.csv'), index=False)
    print(f"Features BGL sauvegardées. {len(X)} fenêtres générées.")

if __name__ == "__main__":
    process_hdfs()
    process_bgl()
