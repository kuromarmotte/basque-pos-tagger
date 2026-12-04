# Présentation du projet

Ce projet mesure l'effet de l'augmentation de données synthétiques sur l'étiquetage morphosyntaxique (POS tagging) du basque, une langue agglutinante à morphologie riche. Les modèles reposent sur XLM-RoBERTa et Qwen3 8B.

---

## 1. Vue d'ensemble

La question posée est simple : des données d'entraînement générées par un grand modèle de langue améliorent-elles l'étiquetage POS du basque ? Trois conditions expérimentales sont comparées.

| Condition | Données d'entraînement | Description |
|:--|:--|:--|
| **A — Référence** | Corpus UD d'origine | XLM-RoBERTa affiné sur les données d'origine |
| **B — LLM direct** | Corpus d'origine + 200 phrases synthétiques | Phrases générées et annotées en POS directement par Qwen3 8B |
| **C — Agentique** | Corpus d'origine + 200 phrases synthétiques | Données générées puis vérifiées par un workflow agentique |

Les trois modèles partagent l'architecture de base XLM-RoBERTa et sont entraînés séparément. L'objectif principal : déterminer si la génération et la vérification agentiques apportent un avantage sur l'augmentation directe par LLM.

---

## 2. Structure du dépôt

```text
basque-pos-tagger/
│
├── app.py
├── mcp_server.py
├── README.md
├── requirements.txt
│
├── data/
│   └── synthetic/
│       ├── B_llm_direct/
│       └── C_agentic/
│
├── notebooks/
│   ├── analysis_synthetic_data.ipynb
│   └── tests.ipynb
│
├── pos_tagger_configs/
│   ├── A_baseline/
│   ├── B_llm_direct/
│   └── C_agentic/
│
├── results/
│   ├── test_metrics_comparison.csv
│   └── test_metrics_comparison.json
│
└── src/
    ├── agents/
    ├── data/
    ├── evaluation/
    ├── models/
    └── tools/
```

Le corpus UD d'origine et les poids des modèles entraînés ne figurent pas dans le dépôt Git. Le répertoire `data/synthetic/` contient les jeux de données synthétiques et les informations de génération associées. Les notebooks documentent les expériences et l'analyse des données synthétiques.

---

## 3. Installation

### Prérequis

- Python 3.12
- Git
- Un environnement capable d'exécuter l'inférence XLM-RoBERTa
- Ollama et Qwen3 8B (uniquement pour reproduire le workflow de génération des données synthétiques d'origine)

### Cloner le dépôt

```bash
git clone https://github.com/kuromarmotte/basque-agentic-lemmatizer.git
cd basque-agentic-lemmatizer
```

### Créer un environnement virtuel

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Installer les dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Télécharger le jeu de données d'origine

Le projet utilise le treebank UD Basque-BDT de Universal Dependencies. Ce jeu de données n'est pas inclus dans le dépôt et doit être téléchargé séparément.

```bash
mkdir -p data/raw
git clone https://github.com/UniversalDependencies/UD_Basque-BDT.git \
    data/raw/UD_Basque-BDT
```

**Fichiers attendus :**

```text
data/raw/UD_Basque-BDT/
├── eu_bdt-ud-train.conllu
├── eu_bdt-ud-dev.conllu
└── eu_bdt-ud-test.conllu
```

Le jeu de données est distribué sous licence CC BY-NC-SA 3.0. Source : dépôt UD Basque-BDT.

---

## 5. Points de contrôle des modèles entraînés

Les trois points de contrôle ne sont pas stockés dans le dépôt Git : leurs fichiers de poids pèsent environ 1 Go chacun. Pour utiliser l'application Streamlit, les poids correspondants doivent être disponibles en local.

**Arborescence attendue :**

```text
pos_tagger_configs/
│
├── A_baseline/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── training_args.bin
│
├── B_llm_direct/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── training_args.bin
│
└── C_agentic/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── training_args.bin
```

Les fichiers `model.safetensors` doivent être obtenus séparément et placés dans les répertoires correspondants.

> **Remarque :** les configurations de modèle et les fichiers de tokenizer sont inclus dans le dépôt, mais ils ne suffisent pas à l'inférence sans les poids correspondants.

---

## 6. Application Streamlit

Le projet inclut une interface web Streamlit pour tester et comparer les trois étiqueteurs POS. Une fois les points de contrôle disponibles, lancer l'application depuis la racine du projet :

```bash
streamlit run app.py
```

**L'application permet de :**

- Sélectionner un ou plusieurs modèles (A, B et/ou C).
- Saisir une phrase en basque.
- Lancer l'étiquetage POS.
- Comparer les étiquettes UPOS prédites dans un tableau.

Elle utilise les points de contrôle sauvegardés et ne nécessite aucun réentraînement.

---

## 7. Serveur MCP

Le projet fournit aussi un serveur local Model Context Protocol (MCP) qui expose des outils linguistiques fondés sur le corpus d'entraînement UD Basque-BDT. Le serveur utilise le transport entrée/sortie standard (stdio) et doit être lancé par un client compatible MCP.

### Configuration

Le client MCP doit être configuré pour lancer le serveur avec :

- L'exécutable Python de l'environnement virtuel du projet ;
- Le chemin absolu vers `mcp_server.py` ;
- La racine du projet comme répertoire de travail.

Le serveur exige que le corpus d'entraînement UD Basque-BDT soit disponible en local. Il charge le corpus une fois au démarrage et réutilise les fonctions existantes de `src/tools/`.

Pour un test de lancement simple, exécuter depuis la racine du projet :

```bash
python mcp_server.py
```

### Outils MCP disponibles

| Outil | Description |
|:--|:--|
| `lookup_token_tool` | Récupère les annotations UPOS observées, les traits morphologiques et des phrases d'exemple pour un token |
| `get_token_contexts_tool` | Récupère les occurrences d'un token avec le contexte environnant et les annotations |
| `check_examples_tool` | Trouve des phrases d'entraînement dont les séquences d'étiquettes UPOS sont similaires |
| `validate_sentence_tool` | Vérifie la cohérence structurelle d'une phrase synthétique et de ses annotations UPOS |

---

## 8. Résultats expérimentaux

Les modèles ont été évalués sur le jeu de test UD Basque-BDT mis de côté.

### Comparaison des performances

| Modèle | Exactitude | Précision macro | Rappel macro | F1 macro | F1 pondéré |
|:--|--:|--:|--:|--:|--:|
| **A — Référence** | 96,36 % | 78,50 % | 75,68 % | 76,50 % | 96,32 % |
| **B — LLM direct** | 96,33 % | 80,60 % | 78,35 % | **79,17 %** | 96,32 % |
| **C — Agentique** | 96,22 % | 78,34 % | 75,97 % | 76,66 % | 96,19 % |

L'augmentation directe par LLM obtient le meilleur F1 macro, soit 2,67 points de pourcentage de plus que la référence. L'augmentation agentique n'apporte qu'une amélioration marginale de 0,16 point.

Ces résultats suggèrent que l'augmentation de données synthétiques peut améliorer l'étiquetage POS, mais qu'un workflow agentique de génération et de vérification plus complexe ne produit pas nécessairement de meilleures performances en aval.

> **Limite expérimentale :** ces résultats correspondent à une seule exécution expérimentale et ne doivent pas être interprétés comme une preuve de significativité statistique.

Les métriques détaillées se trouvent dans `results/`, l'analyse des données synthétiques dans `notebooks/analysis_synthetic_data.ipynb`.

---

## 9. Reproductibilité et notes d'implémentation

La génération initiale des données synthétiques et les expériences d'entraînement ont été menées principalement dans des notebooks Jupyter. Pendant le développement, le code expérimental n'a pas été systématiquement sauvegardé sous forme de scripts autonomes. Les jeux de données générés, les traces d'agents, les configurations des modèles entraînés, les métriques d'évaluation et les notebooks d'analyse ont en revanche été conservés.

Le pipeline expérimental complet ne peut donc pas être reproduit automatiquement par des scripts autonomes en l'état. Les workflows d'origine de génération et d'entraînement n'ont pas été entièrement reconstruits ni modularisés en scripts exécutables indépendants.

L'application Streamlit et le serveur MCP sont implémentés séparément du processus d'entraînement d'origine. Ils sont utilisables sous réserve que leurs prérequis respectifs soient remplis :

- **Application Streamlit :** nécessite les poids des modèles entraînés.
- **Serveur MCP :** nécessite le corpus d'entraînement UD Basque-BDT d'origine.

---

## 10. Améliorations possibles

Plusieurs pistes pourraient prolonger ce projet :

1. **Reconstruire et modulariser le pipeline expérimental :** convertir les workflows de génération de données et d'entraînement, aujourd'hui dans des notebooks, en scripts autonomes et réutilisables.

2. **Évaluer d'autres modèles de langue :** comparer l'approche actuelle fondée sur Qwen3 8B à un modèle GPT accessible via l'API OpenAI, afin de mesurer l'effet du modèle sous-jacent sur la qualité des données synthétiques et sur les performances d'étiquetage POS en aval.

3. **Améliorer la reproductibilité expérimentale :** rendre possible la reproduction du pipeline complet, de la génération des données synthétiques à l'évaluation finale, au moyen de scripts documentés et réutilisables.

Ces améliorations sont des directions possibles pour la suite et ne font pas partie de l'implémentation actuelle.

---

## 11. Remerciements et sources de données

Ce projet utilise le treebank UD Basque-BDT développé par la communauté Universal Dependencies et ses contributeurs.

**Sources :**

- Dépôt du jeu de données : https://github.com/UniversalDependencies/UD_Basque-BDT
- Universal Dependencies : https://universaldependencies.org/

Les expériences de génération de données synthétiques utilisent Qwen3 8B en local via Ollama. Les modèles d'étiquetage POS reposent sur FacebookAI/xlm-roberta-base.