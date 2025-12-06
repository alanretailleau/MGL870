import sys
import os
import pandas as pd
from drain import LogParser

# Configuration des chemins
INPUT_DIR = 'data'
OUTPUT_DIR = 'experiments/metrics'

# Configuration pour HDFS
# Format spécifique des logs HDFS pour le parsing
HDFS_LOG_FILE = 'HDFS.log'
HDFS_LOG_FORMAT = '<Date> <Time> <Pid> <Level> <Component>: <Content>'
# Regex pour identifier les variables dynamiques (BlockId, IP, etc.)
HDFS_REGEX = [r'blk_-?\d+', r'(\d+\.){3}\d+(:\d+)?']
HDFS_ST = 0.5  # Seuil de similarité pour Drain
HDFS_DEPTH = 4 # Profondeur de l'arbre de parsing

# Configuration pour BGL
# Format spécifique des logs BGL (BlueGene/L)
BGL_LOG_FILE = 'BGL.log'
BGL_LOG_FORMAT = '<Label> <Timestamp> <Date> <Node> <Time> <NodeRepeat> <Type> <Component> <Level> <Content>'
# Regex pour identifier les variables dynamiques (Core IDs, etc.)
BGL_REGEX = [r'core\.\d+']
BGL_ST = 0.5
BGL_DEPTH = 4

def parse_hdfs():
    """
    Fonction pour parser les logs HDFS en utilisant l'algorithme Drain.
    
    Le parsing transforme les lignes de logs brutes en événements structurés (EventId).
    Les résultats sont sauvegardés dans experiments/metrics/HDFS/.
    """
    print("Début du parsing HDFS...")
    input_dir = os.path.join(INPUT_DIR, 'HDFS_v1')
    output_dir = os.path.join(OUTPUT_DIR, 'HDFS')
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Initialisation et exécution du parser Drain
    parser = LogParser(log_format=HDFS_LOG_FORMAT, indir=input_dir, outdir=output_dir, 
                       depth=HDFS_DEPTH, st=HDFS_ST, rex=HDFS_REGEX)
    parser.parse(HDFS_LOG_FILE)
    print("Parsing HDFS terminé. Résultats dans", output_dir)

def parse_bgl():
    """
    Fonction pour parser les logs BGL en utilisant l'algorithme Drain.
    
    Le parsing transforme les lignes de logs brutes en événements structurés (EventId).
    Les résultats sont sauvegardés dans experiments/metrics/BGL/.
    """
    print("Début du parsing BGL...")
    input_dir = os.path.join(INPUT_DIR, 'BGL')
    output_dir = os.path.join(OUTPUT_DIR, 'BGL')

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Initialisation et exécution du parser Drain
    parser = LogParser(log_format=BGL_LOG_FORMAT, indir=input_dir, outdir=output_dir, 
                       depth=BGL_DEPTH, st=BGL_ST, rex=BGL_REGEX)
    parser.parse(BGL_LOG_FILE)
    print("Parsing BGL terminé. Résultats dans", output_dir)

if __name__ == "__main__":
    # Exécution du parsing pour les deux datasets si le script est lancé directement
    parse_hdfs()
    parse_bgl()
