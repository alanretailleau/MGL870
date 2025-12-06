import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from utils import save_plot

# Configuration des dossiers de sortie
METRICS_DIR = 'experiments/metrics'
FIGURES_DIR = 'experiments/figures'

def evaluate_model(model, X_test, y_test, model_name, dataset_name):
    """
    Évalue un modèle entraîné sur le jeu de test et génère les métriques et graphiques.
    
    Args:
        model: Le modèle entraîné (ou pipeline).
        X_test: Features de test.
        y_test: Labels de test.
        model_name: Nom du modèle (ex: 'LogisticRegression').
        dataset_name: Nom du dataset (ex: 'HDFS').
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calcul des métriques standards
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"--- {model_name} ({dataset_name}) ---")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    
    # Génération et sauvegarde de la Courbe ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
    plt.plot([0, 1], [0, 1], 'k--') # Diagonale aléatoire
    plt.title(f'ROC Curve - {model_name} ({dataset_name})')
    plt.legend()
    save_plot(plt.gcf(), f'roc_{dataset_name}_{model_name}.png')
    plt.close()
    
    # Génération et sauvegarde de la Matrice de Confusion
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name} ({dataset_name})')
    save_plot(plt.gcf(), f'cm_{dataset_name}_{model_name}.png')
    plt.close()
    
    return {'Model': model_name, 'Dataset': dataset_name, 'Precision': precision, 'Recall': recall, 'F1': f1, 'AUC': auc}

def drop_high_correlation(X_train, X_test, threshold=0.9):
    """
    Supprime les features fortement corrélées pour réduire la redondance.
    
    IMPORTANT (Anti-Leakage) :
    La matrice de corrélation est calculée UNIQUEMENT sur le Train set.
    Les colonnes identifiées sont ensuite supprimées du Train et du Test set.
    Cela évite que des informations du Test set n'influencent la sélection des features.
    """
    print("Calcul de la corrélation sur le Train set...")
    corr_matrix = X_train.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    
    print(f"Suppression de {len(to_drop)} features corrélées.")
    X_train_reduced = X_train.drop(columns=to_drop)
    X_test_reduced = X_test.drop(columns=to_drop)
    
    return X_train_reduced, X_test_reduced

def run_modeling(dataset_name):
    """
    Exécute le pipeline complet de modélisation pour un dataset donné.
    
    Étapes :
    1. Chargement des données (X, y).
    2. Split Train/Test Temporel (shuffle=False).
    3. Nettoyage spécifique (Anti-Leakage) :
       - HDFS : Suppression des indicateurs triviaux.
       - BGL : Suppression du buffer de chevauchement.
    4. Sélection de features (Corrélation).
    5. Entraînement et évaluation (Logistic Regression, Random Forest).
    """
    print(f"Début de la modélisation pour {dataset_name}...")
    
    # Chargement des données
    X_path = os.path.join(METRICS_DIR, f'{dataset_name.lower()}_X.csv')
    y_path = os.path.join(METRICS_DIR, f'{dataset_name.lower()}_y.csv')
    
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        print(f"Erreur: Données pour {dataset_name} introuvables.")
        return
    
    X = pd.read_csv(X_path)
    y = pd.read_csv(y_path).values.ravel()
    
    # Split train/test (Temporel Strict)
    # shuffle=False est CRUCIAL pour éviter le Data Leakage temporel.
    # On respecte l'ordre chronologique : on entraîne sur le passé, on teste sur le futur.
    print("Split Train/Test (Temporel, shuffle=False)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, shuffle=False)
    
    # HDFS Specific Leakage Removal
    if dataset_name == 'HDFS':
        print("HDFS détecté : Suppression des indicateurs triviaux d'anomalie (P(Anomaly|Present) > 0.99)...")
        # Ces features (E13, E15...) sont des messages d'erreur explicites ("Error", "Failure").
        # Les inclure rendrait la tâche triviale pour le modèle. On les supprime pour forcer l'apprentissage de patterns complexes.
        trivial_features = [
            'E13', 'E14', 'E15', 'E17', 'E18', 'E19', 'E20', 'E21', 'E22', 'E23', 
            'E24', 'E25', 'E26', 'E27', 'E28', 'E29', 'E30', 'E33', 'E35', 'E36', 
            'E37', 'E38', 'E39', 'E40', 'E41', 'E42', 'E43', 'E44', 'E45', 'E46', 'E47'
        ]
        # On ne supprime que celles qui existent dans le dataset actuel
        to_drop = [col for col in trivial_features if col in X_train.columns]
        print(f"Suppression de {len(to_drop)} features triviales : {to_drop}")
        X_train = X_train.drop(columns=to_drop)
        X_test = X_test.drop(columns=to_drop)

    # Gestion du chevauchement pour BGL
    if dataset_name == 'BGL':
        print("BGL détecté : Suppression du buffer de chevauchement dans le Test set...")
        # Les fenêtres glissantes se chevauchent. Si une fenêtre de train finit à T, 
        # une fenêtre de test commençant à T-29min contient des données déjà vues.
        # Il faut supprimer les premières fenêtres du test set correspondant à la taille de la fenêtre (30 min).
        buffer_size = 30 # 30 fenêtres de 1 min
        if len(X_test) > buffer_size:
            X_test = X_test.iloc[buffer_size:]
            y_test = y_test[buffer_size:]
            print(f"Buffer de {buffer_size} fenêtres supprimé.")
        else:
            print("Attention: Test set trop petit pour le buffer.")

    # Feature Selection (Basée uniquement sur Train)
    X_train, X_test = drop_high_correlation(X_train, X_test)
    
    results = []
    
    # Pipeline avec SMOTE et Scaling
    # Utilisation d'un Pipeline imblearn pour gérer correctement le SMOTE :
    # Le SMOTE (sur-échantillonnage) est appliqué UNIQUEMENT sur le Train set lors du fit().
    # Le Test set reste intact (pas de SMOTE), ce qui est essentiel pour une évaluation réaliste.
    
    # Logistic Regression
    print("Entraînement LogisticRegression...")
    lr_pipeline = Pipeline([
        ('scaler', StandardScaler()), # Normalisation des données
        ('smote', SMOTE(random_state=42)), # Gestion du déséquilibre de classes
        ('model', LogisticRegression(max_iter=1000))
    ])
    lr_pipeline.fit(X_train, y_train)
    results.append(evaluate_model(lr_pipeline, X_test, y_test, 'LogisticRegression', dataset_name))
    
    # Random Forest
    print("Entraînement RandomForest...")
    rf_pipeline = Pipeline([
        ('scaler', StandardScaler()), # RF n'a pas besoin de scaling théoriquement, mais utile pour la cohérence du pipeline
        ('smote', SMOTE(random_state=42)),
        ('model', RandomForestClassifier(n_estimators=300, random_state=42))
    ])
    rf_pipeline.fit(X_train, y_train)
    results.append(evaluate_model(rf_pipeline, X_test, y_test, 'RandomForest', dataset_name))
    
    # Feature Importance (Random Forest)
    # Permet de visualiser quelles features (EventId) sont les plus discriminantes.
    rf_model = rf_pipeline.named_steps['model']
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:20] # Top 20
    
    plt.figure(figsize=(10, 6))
    plt.title(f'Feature Importances - RandomForest ({dataset_name})')
    plt.bar(range(len(indices)), importances[indices], align='center')
    plt.xticks(range(len(indices)), [X_train.columns[i] for i in indices], rotation=90)
    plt.tight_layout()
    save_plot(plt.gcf(), f'feature_importance_{dataset_name}.png')
    plt.close()
    
    # Sauvegarde des résultats numériques
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(METRICS_DIR, f'results_{dataset_name}.csv'), index=False)
    print(f"Résultats sauvegardés pour {dataset_name}.")

if __name__ == "__main__":
    run_modeling('HDFS')
    run_modeling('BGL')
