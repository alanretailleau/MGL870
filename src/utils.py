import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd

def save_plot(fig, filename, output_dir='experiments/figures'):
    """
    Sauvegarde une figure matplotlib dans le dossier spécifié.
    
    Args:
        fig: L'objet figure matplotlib.
        filename: Le nom du fichier de sortie (ex: 'roc_curve.png').
        output_dir: Le dossier de destination.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    path = os.path.join(output_dir, filename)
    fig.savefig(path)
    print(f"Figure sauvegardée : {path}")

def plot_correlation_heatmap(df, filename):
    """
    Génère et sauvegarde une heatmap de corrélation pour un DataFrame donné.
    """
    plt.figure(figsize=(12, 10))
    sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
    plt.title('Matrice de Corrélation')
    save_plot(plt.gcf(), filename)
    plt.close()

def load_data(path):
    """
    Charge un fichier CSV et retourne un DataFrame pandas.
    """
    return pd.read_csv(path)
