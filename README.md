# 🏠 Projet Immobilier — Analyse, Modélisation Multinomiale et MLOps

## 1. Présentation du projet

Ce projet consiste à développer une solution de Data Science et de MLOps appliquée au secteur immobilier au Congo.

L'objectif est d'exploiter des données immobilières afin d'étudier les caractéristiques des logements, d'identifier les facteurs associés à leur location et de construire un système intelligent de classification et de scoring immobilier.

Le projet suit une démarche complète, allant de l'audit et du nettoyage des données jusqu'à la modélisation prédictive, à l'évaluation des performances et au déploiement d'une application interactive avec Streamlit.

## 2. Objectifs du projet

Les principaux objectifs sont :

- Auditer et nettoyer les données immobilières.
- Réaliser une analyse exploratoire des données (EDA).
- Étudier les relations entre les variables numériques et catégorielles.
- Réaliser une Analyse en Composantes Principales (ACP).
- Réaliser une Analyse des Correspondances Multiples (ACM).
- Développer un modèle de régression logistique multinomiale.
- Évaluer et interpréter les performances du modèle.
- Développer une application interactive avec Streamlit.
- Mettre en place une démarche MLOps intégrant la sauvegarde du modèle, le scoring et la surveillance des performances.

## 3. Méthodologie et avancement

Le projet est organisé en plusieurs étapes.

### Étape 1 — Audit et nettoyage des données

- Inspection de la structure du jeu de données.
- Vérification des types de variables.
- Identification des valeurs manquantes.
- Recherche des doublons et des incohérences.
- Analyse et traitement des valeurs extrêmes.
- Nettoyage et préparation des données.
- Génération d'un rapport d'audit.

### Étape 2 — Analyse exploratoire des données (EDA)

- Statistiques descriptives.
- Analyse des distributions des variables.
- Visualisation des variables numériques.
- Analyse des variables catégorielles.
- Étude des relations entre les variables.
- Tests statistiques et analyses comparatives.

### Étape 3 — Cartographie et analyses factorielles

- Exploration de la répartition géographique des logements.
- Visualisation cartographique des biens immobiliers.
- Analyse en Composantes Principales (ACP).
- Analyse des Correspondances Multiples (ACM).
- Interprétation des axes factoriels et des inerties.

### Étape 4 — Modélisation et évaluation

- Préparation des variables explicatives.
- Construction d'un modèle de régression logistique multinomiale.
- Entraînement et validation du modèle.
- Évaluation avec des métriques adaptées à la classification multiclasse.
- Analyse de la matrice de confusion.
- Interprétation des résultats et des probabilités prédites.

### Étape 5 — Application Streamlit et MLOps

- Développement d'une interface interactive.
- Exploration des données et visualisation.
- Simulation et scoring immobilier.
- Sauvegarde et chargement des modèles.
- Journalisation des prédictions.
- Surveillance de la dérive des données et des prédictions.
- Suivi des performances du système.

## 4. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| Pandas | Manipulation des données |
| NumPy | Calcul numérique |
| Scikit-learn | Prétraitement et modélisation |
| Matplotlib | Visualisation |
| Seaborn | Analyse graphique |
| Plotly | Visualisations interactives |
| Folium | Cartographie |
| Streamlit | Application interactive |
| Jupyter Notebook | Exploration et expérimentation |
| Git et GitHub | Gestion du code et collaboration |
| uv | Gestion des dépendances et de l'environnement |

## 5. Organisation du projet

```text
projet-immobilier/
│
├── data/
│   ├── raw/
│   │   └── immobilier_location_rapide_projet2.sav
│   │
│   └── processed/
│       └── immobilier_nettoye.csv
│
├── notebooks/
│   ├── Projet_immobilier_etapes_1_a_3.ipynb
│   └── Projet_immobilier_etapes_1_a_4.ipynb
│
├── src/
│   ├── 01_audit_nettoyage.py
│   ├── 02_analyse_exploratoire.py
│   ├── 03_cartographie_acp_acm.py
│   └── __init__.py
│
├── outputs/
│   ├── eda/
│   ├── point4/
│   └── rapport_audit.json
│
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
└── .python-version
```

Les dossiers et scripts liés à la modélisation et à l'application Streamlit seront intégrés au fur et à mesure de l'avancement du projet.

## 6. Organisation de l'équipe

Le projet est réalisé par trois membres.

| Membre | Responsabilités | Branche Git |
|---|---|---|
| Naura | Audit, nettoyage, EDA, cartographie, ACP et ACM | `feature/naura-audit-eda-acp-acm` |
| Matthieu | Modélisation multinomiale et évaluation du modèle | `feature/matthieu-modelisation-evaluation` |
| Wilfrid | Développement Streamlit et intégration MLOps | `feature/wilfrid-streamlit-mlops` |

Chaque membre travaille sur sa propre branche afin de faciliter le développement parallèle et l'intégration des différentes parties.

## 7. Installation du projet

### Prérequis

- Python
- Git
- uv

### Cloner le dépôt

```bash
git clone https://github.com/naurahdata/projet-immobilier.git
```

Accéder au dossier :

```bash
cd projet-immobilier
```

### Installer les dépendances

```bash
uv sync
```

### Activer l'environnement virtuel sous Windows

```powershell
.venv\Scripts\Activate.ps1
```

## 8. Exécution des scripts

Depuis la racine du projet :

**Audit et nettoyage :**

```bash
uv run python src/01_audit_nettoyage.py
```

**Analyse exploratoire :**

```bash
uv run python src/02_analyse_exploratoire.py
```

**Cartographie, ACP et ACM :**

```bash
uv run python src/03_cartographie_acp_acm.py
```

Les résultats des analyses sont enregistrés dans le dossier `outputs/`.

## 9. Collaboration avec Git

Pour récupérer les dernières modifications :

```bash
git pull
```

Pour travailler sur sa branche personnelle :

```bash
git switch nom-de-votre-branche
```

Pour enregistrer et envoyer ses modifications :

```bash
git add .
git commit -m "Description des modifications"
git push
```

L'intégration des travaux des membres se fera progressivement à travers des Pull Requests sur GitHub.

## 10. Résultat attendu

À la fin du projet, nous souhaitons obtenir une solution complète permettant :

- D'explorer et de comprendre les données immobilières.
- D'identifier les caractéristiques importantes des logements.
- De classer les biens immobiliers selon les segments de location étudiés.
- D'obtenir des prédictions et des scores.
- De visualiser les résultats dans une application Streamlit.
- De surveiller le comportement du modèle dans le temps grâce aux mécanismes MLOps.

---

**Projet académique — Data Science et MLOps**  
**Domaine : Immobilier au Congo**  
**Équipe : Naura, Matthieu Pedro et Wilfrid**