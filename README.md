# MGL870 Lab 2 : Détection d'Anomalies par Apprentissage Automatique

## Description
Ce projet implémente un pipeline automatisé pour la détection d'anomalies sur les logs HDFS et BGL en utilisant des techniques d'apprentissage automatique (Machine Learning).
Il couvre l'analyse des logs (parsing avec Drain), l'extraction de caractéristiques (feature engineering) et la modélisation (Régression Logistique, Forêt Aléatoire).

## Structure du Projet
- `data/` : Contient les logs bruts (HDFS_v1, BGL).
- `src/` : Code source Python.
  - `parsing.py` : Parsing des logs utilisant l'algorithme Drain.
  - `features.py` : Extraction des features et construction des séquences (fenêtrage, tri temporel).
  - `modeling.py` : Entraînement des modèles, évaluation et génération des métriques.
  - `pipeline.py` : Script principal d'orchestration du projet.
  - `utils.py` : Fonctions utilitaires (graphiques, chargement de données).
  - `drain.py` : Implémentation de l'algorithme de parsing Drain.
- `experiments/` :
  - `figures/` : Graphiques générés (Courbes ROC, Matrices de Confusion, etc.).
  - `metrics/` : Logs parsés et matrices de features (X, y).
- `report/` : Rapport final du projet.

## Utilisation
Pour exécuter le pipeline complet (Parsing -> Features -> Modélisation) :
```bash
python src/pipeline.py
```

## Prérequis
- Python 3.x
- Pandas, NumPy, Scikit-learn, Imbalanced-learn, Matplotlib, Seaborn
