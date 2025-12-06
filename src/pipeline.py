import parsing
import features
import modeling
import time

def main():
    """
    Fonction principale pour exécuter le pipeline complet du laboratoire MGL870.
    
    Ce script orchestre les trois étapes principales du projet :
    1. Parsing : Transformation des logs bruts (texte) en logs structurés (événements).
    2. Feature Engineering : Transformation des logs structurés en matrices numériques (X, y) adaptées au ML.
    3. Modélisation : Entraînement et évaluation des modèles (Logistic Regression, Random Forest).
    """
    start_time = time.time()
    print("=== Démarrage du Pipeline MGL870 Lab 2 ===")

    # 1. Parsing des logs
    # Cette étape utilise l'algorithme Drain pour extraire des templates d'événements.
    print("\n--- Étape 1 : Parsing des Logs ---")
    parsing.parse_hdfs()
    parsing.parse_bgl()

    # 2. Feature Engineering
    # Cette étape construit les matrices de features.
    # Pour HDFS : Agrégation par BlockId.
    # Pour BGL : Fenêtrage glissant (Sliding Window).
    print("\n--- Étape 2 : Feature Engineering ---")
    features.process_hdfs()
    features.process_bgl()

    # 3. Modélisation
    # Cette étape entraîne les modèles et génère les résultats.
    # Elle inclut la gestion du déséquilibre (SMOTE) et l'évaluation (ROC, AUC, F1).
    print("\n--- Étape 3 : Modélisation et Évaluation ---")
    modeling.run_modeling('HDFS')
    modeling.run_modeling('BGL')

    end_time = time.time()
    duration = end_time - start_time
    print(f"\n=== Pipeline terminé en {duration:.2f} secondes ===")

if __name__ == "__main__":
    main()
