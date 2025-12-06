import re
import os
import pandas as pd
import numpy as np
from datetime import datetime

class LogGroup:
    """
    Classe représentant un groupe de logs (Cluster) identifié par Drain.
    """
    def __init__(self, logTemplate, eventId):
        self.logTemplate = logTemplate
        self.eventId = eventId

class LogParser:
    """
    Implémentation de l'algorithme Drain pour le parsing de logs.
    Drain est un algorithme basé sur un arbre de profondeur fixe pour grouper les logs similaires.
    """
    def __init__(self, log_format, indir='./', outdir='./result/', depth=4, st=0.4, rex=[], max_lines=None):
        """
        Initialisation du parser Drain.
        :param log_format: Format du log (ex: '<Date> <Time> <Content>')
        :param indir: Dossier contenant le fichier de log brut
        :param outdir: Dossier de sortie pour les résultats
        :param depth: Profondeur de l'arbre de parsing (paramètre clé de Drain)
        :param st: Seuil de similarité (Similarity Threshold) pour fusionner des groupes
        :param rex: Liste d'expressions régulières pour pré-traiter les variables (IP, ID, etc.)
        """
        self.path = indir
        self.depth = depth - 2
        self.st = st
        self.logName = None
        self.savePath = outdir
        self.df_log = None
        self.log_format = log_format
        self.rex = [re.compile(r) for r in rex]
        self.max_lines = max_lines
        self.logClustL = []

    def hasNumbers(self, s):
        return any(char.isdigit() for char in s)

    def treeSearch(self, rn, seq):
        """
        Recherche dans l'arbre pour trouver le groupe le plus approprié pour une nouvelle séquence de log.
        """
        retLogClust = None
        seqLen = len(seq)
        if seqLen not in rn.childD:
            return retLogClust
        parentn = rn.childD[seqLen]

        currentDepth = 1
        for token in seq:
            if currentDepth >= self.depth or currentDepth > seqLen:
                break
            if token in parentn.childD:
                parentn = parentn.childD[token]
            elif '<*>' in parentn.childD:
                parentn = parentn.childD['<*>']
            else:
                return retLogClust
            currentDepth += 1

        logClustL = parentn.childD.get('logClust', [])
        retLogClust = self.fastMatch(logClustL, seq)
        return retLogClust

    def addSeqToPrefixTree(self, rn, logClust):
        """
        Ajoute un nouveau groupe de logs (Cluster) dans l'arbre.
        """
        seqLen = len(logClust.logTemplate)
        if seqLen not in rn.childD:
            firstLayerNode = Node(depth=1, digitOrToken=seqLen)
            rn.childD[seqLen] = firstLayerNode
        parentn = rn.childD[seqLen]

        currentDepth = 1
        for token in logClust.logTemplate:
            if currentDepth >= self.depth or currentDepth > seqLen:
                break
            if token not in parentn.childD:
                if self.hasNumbers(token):
                    if '<*>' not in parentn.childD:
                        newNode = Node(depth=currentDepth + 1, digitOrToken='<*>')
                        parentn.childD['<*>'] = newNode
                    parentn = parentn.childD['<*>']
                else:
                    if token not in parentn.childD:
                        newNode = Node(depth=currentDepth + 1, digitOrToken=token)
                        parentn.childD[token] = newNode
                    parentn = parentn.childD[token]
            else:
                parentn = parentn.childD[token]
            currentDepth += 1

        if 'logClust' not in parentn.childD:
            parentn.childD['logClust'] = [logClust]
        else:
            parentn.childD['logClust'].append(logClust)

    def seqDist(self, seq1, seq2):
        """
        Calcule la distance de similarité entre deux séquences.
        """
        assert len(seq1) == len(seq2)
        simTokens = 0
        numOfPar = 0
        for token1, token2 in zip(seq1, seq2):
            if token1 == '<*>':
                numOfPar += 1
                continue
            if token1 == token2:
                simTokens += 1
        retVal = float(simTokens) / len(seq1)
        return retVal, numOfPar

    def fastMatch(self, logClustL, seq):
        """
        Trouve le cluster le plus similaire dans une liste donnée.
        """
        retLogClust = None
        maxSim = -1
        maxNumOfPara = -1
        maxClust = None

        for logClust in logClustL:
            curSim, curNumOfPara = self.seqDist(logClust.logTemplate, seq)
            if curSim > maxSim or (curSim == maxSim and curNumOfPara > maxNumOfPara):
                maxSim = curSim
                maxNumOfPara = curNumOfPara
                maxClust = logClust

        if maxSim >= self.st:
            retLogClust = maxClust

        return retLogClust

    def getTemplate(self, seq1, seq2):
        """
        Génère un template commun en remplaçant les différences par des wildcards <*>.
        """
        assert len(seq1) == len(seq2)
        retVal = []
        i = 0
        for token1, token2 in zip(seq1, seq2):
            if token1 == token2:
                retVal.append(token1)
            else:
                retVal.append('<*>')
            i += 1
        return retVal

    def outputResult(self, df_log):
        """
        Sauvegarde les résultats du parsing (logs structurés et templates).
        """
        if not os.path.exists(self.savePath):
            os.makedirs(self.savePath)
        
        # Output structured logs
        df_log.to_csv(os.path.join(self.savePath, self.logName + '_structured.csv'), index=False)
        
        # Output templates
        templates = [('E' + str(lg.eventId), ' '.join(lg.logTemplate), lg.logTemplate.count('<*>')) for lg in self.logClustL]
        df_templates = pd.DataFrame(templates, columns=['EventId', 'EventTemplate', 'Occurrences'])
        df_templates.to_csv(os.path.join(self.savePath, self.logName + '_templates.csv'), index=False)

    def printTree(self, node, dep):
        pStr = ''
        for i in range(dep):
            pStr += '\t'
        if node.depth == 0:
            pStr += 'Root'
        elif node.depth == 1:
            pStr += '<' + str(node.digitOrToken) + '>'
        else:
            pStr += node.digitOrToken
        print(pStr)
        if node.depth == self.depth:
            return 1
        for child in node.childD:
            self.printTree(node.childD[child], dep + 1)

    def parse(self, logName):
        """
        Méthode principale pour parser un fichier de log.
        """
        print('Parsing file: ' + os.path.join(self.path, logName))
        self.logName = logName
        self.load_data()
        rootNode = Node()
        logCluL = []

        count = 0
        for idx, line in self.df_log.iterrows():
            logID = line['LineId']
            logmessageL = list(filter(lambda x: x != '', re.split(r'[\s=:,]', self.preprocess(line['Content']))))
            constLogMessL = [w for w in logmessageL if w != '']

            matchCluster = self.treeSearch(rootNode, constLogMessL)

            if matchCluster is None:
                newCluster = LogGroup(logTemplate=constLogMessL, eventId=len(logCluL) + 1)
                logCluL.append(newCluster)
                self.addSeqToPrefixTree(rootNode, newCluster)
                self.df_log.at[idx, 'EventId'] = 'E' + str(newCluster.eventId)
                self.df_log.at[idx, 'EventTemplate'] = ' '.join(newCluster.logTemplate)
            else:
                newTemplate = self.getTemplate(constLogMessL, matchCluster.logTemplate)
                matchCluster.logTemplate = newTemplate
                if ' '.join(newTemplate) != ' '.join(matchCluster.logTemplate):
                     pass
                self.df_log.at[idx, 'EventId'] = 'E' + str(matchCluster.eventId)
                self.df_log.at[idx, 'EventTemplate'] = ' '.join(matchCluster.logTemplate)

            count += 1
            if count % 1000 == 0 or count == len(self.df_log):
                print('Processed {0:.1f}% of log lines.'.format(count * 100.0 / len(self.df_log)))

        self.logClustL = logCluL
        self.outputResult(self.df_log)

    def load_data(self):
        headers, regex = self.generate_logformat_regex(self.log_format)
        self.df_log = self.log_to_dataframe(os.path.join(self.path, self.logName), regex, headers, self.log_format, self.max_lines)

    def preprocess(self, line):
        for currentRex in self.rex:
            line = currentRex.sub('<*>', line)
        return line

    def log_to_dataframe(self, log_file, regex, headers, logformat, max_lines=None):
        log_messages = []
        linecount = 0
        with open(log_file, 'r', encoding='utf-8', errors='ignore') as fin:
            for line in fin.readlines():
                if max_lines and linecount >= max_lines:
                    break
                try:
                    match = regex.search(line.strip())
                    message = [match.group(header) for header in headers]
                    message.append(linecount + 1) # LineId
                    log_messages.append(message)
                    linecount += 1
                except Exception as e:
                    pass
        logdf = pd.DataFrame(log_messages, columns=headers + ['LineId'])
        logdf.insert(0, 'LineId', logdf.pop('LineId'))
        return logdf

    def generate_logformat_regex(self, logformat):
        headers = []
        splitters = re.split(r'(<[^<>]+>)', logformat)
        regex = ''
        for k in range(len(splitters)):
            if k % 2 == 0:
                splitter = re.sub(' +', '\\\s+', splitters[k])
                regex += splitter
            else:
                header = splitters[k].strip('<').strip('>')
                regex += '(?P<%s>.*?)' % header
                headers.append(header)
        regex = re.compile('^' + regex + '$')
        return headers, regex

class Node:
    def __init__(self, depth=0, digitOrToken=None):
        self.childD = dict()
        self.depth = depth
        self.digitOrToken = digitOrToken
