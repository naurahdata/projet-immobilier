# 🏠 Prédiction de la mise en location rapide d'un bien immobilier

### Régression logistique binaire vs XGBoost — Application Streamlit et MLOps

## 1. Présentation du projet

Ce projet de Data Science consiste à développer une solution intelligente permettant de prédire la probabilité qu'un bien immobilier soit loué rapidement en République du Congo.

Dans le secteur immobilier, la durée pendant laquelle un logement reste vacant représente un enjeu économique important pour les propriétaires et les agences immobilières. Une mise en location tardive peut entraîner des pertes financières et révéler un mauvais positionnement du bien sur le marché.

L'objectif est de construire des modèles de Machine Learning capables d'identifier les caractéristiques qui favorisent une location rapide et de comparer leurs performances.

Le projet associe analyse statistique, apprentissage supervisé, visualisation interactive et pratiques MLOps.

**Important :** le projet utilise une nouvelle base de données immobilières. Les traitements et les modèles seront adaptés à la structure réelle de cette base.

## 2. Problématique

Comment développer une application web intelligente permettant d'estimer la probabilité qu'un logement soit loué rapidement à partir de ses caractéristiques immobilières, tout en comparant plusieurs modèles prédictifs et en intégrant un système de surveillance de leurs performances ?

## 3. Objectifs du projet

Les objectifs principaux sont :

- Auditer et nettoyer la nouvelle base de données immobilières.
- Identifier et corriger les anomalies de saisie.
- Traiter les valeurs manquantes et les valeurs extrêmes.
- Réaliser une analyse statistique descriptive et exploratoire.
- Étudier les relations entre les caractéristiques des biens et leur rapidité de location.
- Réaliser une cartographie et des analyses multidimensionnelles.
- Construire un modèle de régression logistique binaire.
- Construire un modèle de boosting (XGBoost ou HistGradientBoosting).
- Comparer les performances des modèles.
- Interpréter les résultats à l'aide des coefficients et des Odds Ratios.
- Développer une application interactive avec Streamlit.
- Mettre en place un dispositif de journalisation et de surveillance de dérive (MLOps).

## 4. Méthodologie du projet

### Étape 1 — Audit et nettoyage des données

- Inspection de la structure de la nouvelle base.
- Vérification des types de variables.
- Identification des valeurs manquantes.
- Détection des doublons.
- Recherche des incohérences et des erreurs de saisie.
- Analyse des valeurs extrêmes.
- Nettoyage et harmonisation des variables.
- Création de variables pertinentes pour la modélisation.

### Étape 2 — Analyse exploratoire des données (EDA)

- Calcul des statistiques descriptives.
- Étude des distributions des variables.
- Analyse des variables numériques et catégorielles.
- Réalisation de tableaux croisés.
- Tests statistiques du Chi-deux.
- Tests de comparaison de moyennes ou de médianes.
- Étude des relations entre les caractéristiques immobilières et la rapidité de location.

### Étape 3 — Cartographie et analyses multidimensionnelles

- Visualisation géographique des biens immobiliers.
- Cartographie interactive avec Streamlit.
- Analyse en Composantes Principales (ACP).
- Analyse des Correspondances Multiples (ACM).
- Interprétation des dimensions et des facteurs structurants.

### Étape 4 — Modélisation et évaluation

Deux approches de classification binaire seront étudiées.

**Modèle 1 : Régression logistique binaire**

- Préparation des variables explicatives.
- Entraînement du modèle.
- Analyse des coefficients.
- Interprétation des Odds Ratios.
- Évaluation des performances.

**Modèle 2 : XGBoost / Gradient Boosting**

- Entraînement d'un modèle de boosting.
- Optimisation éventuelle des hyperparamètres.
- Évaluation des performances.
- Comparaison avec la régression logistique.

**Indicateurs d'évaluation :**

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC AUC.
- Matrice de confusion.
- Courbe ROC.

### Étape 5 — Développement de l'application Streamlit

L'application sera organisée en plusieurs pages :

1. **Contexte et comparaison des modèles** : présentation du problème et des résultats.
2. **Exploration et cartographie** : visualisations, carte interactive, ACP et ACM.
3. **Évaluation des modèles** : métriques, courbes ROC et comparaison.
4. **Simulateur immobilier** : saisie des caractéristiques d'un logement et estimation de sa probabilité de location rapide.
5. **Journal d'audit et surveillance** : suivi des prédictions et détection des dérives.

### Étape 6 — Mise en place du MLOps

- Sauvegarde des modèles entraînés au format `.joblib`.
- Sauvegarde des métadonnées au format `.json`.
- Chargement des modèles sans réentraînement systématique.
- Journalisation des prédictions.
- Suivi des probabilités produites.
- Surveillance de la dérive des données (Data Drift).
- Surveillance de la dérive des prédictions (Prediction Drift).
- Utilisation du test de Kolmogorov-Smirnov pour les variables numériques.
- Utilisation du Chi-deux pour les variables catégorielles.
- Comparaison des distributions des scores prédits.

## 5. Technologies et outils

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| Pandas | Manipulation des données |
| NumPy | Calcul numérique |
| Scikit-learn | Prétraitement, classification et évaluation |
| XGBoost | Modèle de boosting |
| Statsmodels | Analyse statistique et régression logistique |
| Matplotlib | Visualisation |
| Seaborn | Analyse graphique |
| Plotly | Visualisations interactives |
| Streamlit | Développement de l'application web |
| Folium | Cartographie |
| Jupyter Notebook | Exploration et expérimentation |
| Joblib | Sauvegarde des modèles |
| Git et GitHub | Versionnement et collaboration |
| uv | Gestion de l'environnement et des dépendances |

## 6. Organisation de l'équipe

Le projet est réalisé par trois membres.

| Membre | Responsabilités | Branche Git |
|---|---|---|
| Naura | Audit, nettoyage, analyse exploratoire, cartographie, ACP et ACM | `feature/naura-audit-eda-acp-acm` |
| Matthieu | Régression logistique binaire, XGBoost/Boosting et évaluation comparative | `feature/matthieu-modelisation-evaluation` |
| Wilfrid | Application Streamlit, intégration des modèles et MLOps | `feature/wilfrid-streamlit-mlops` |

Chaque membre travaille sur sa branche personnelle. Les développements seront ensuite intégrés progressivement dans la branche principale `main` après vérification.

## 7. Structure du projet

```text
projet-immobilier/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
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
├── models/
│
├── app/
│
├── tests/
│
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
└── .python-version
```

Les dossiers `models`, `app` et `tests` accueilleront progressivement les composants de modélisation, de déploiement et de validation.

## 8. Installation et configuration

### Prérequis

- Python
- Git
- uv

### Cloner le dépôt

```bash
git clone https://github.com/naurahdata/projet-immobilier.git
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

## 9. Exécution des premières analyses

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

Les résultats sont enregistrés dans le dossier `outputs/`.

## 10. Collaboration Git et GitHub

La branche `main` constitue la branche principale du projet.

Pour récupérer les dernières modifications de sa branche :

```bash
git pull
```

Pour changer de branche :

```bash
git switch nom-de-votre-branche
```

Pour enregistrer ses modifications :

```bash
git add .
git commit -m "Description des modifications"
git push
```

Les travaux seront intégrés dans `main` à travers des Pull Requests après vérification.

## 11. Résultats attendus

À la fin du projet, nous souhaitons disposer :

- D'une base immobilière auditée et préparée.
- D'une analyse statistique et exploratoire documentée.
- D'une cartographie interactive des biens.
- De deux modèles de classification binaire entraînés et comparés.
- D'une interprétation des facteurs associés à la location rapide.
- D'une application Streamlit permettant de réaliser des simulations.
- D'un système de sauvegarde et de journalisation des prédictions.
- D'un mécanisme de surveillance de la dérive des données et des prédictions.

---

**Projet académique — Licence 3 Data Science**  
**Domaine : Immobilier et Intelligence Artificielle**  
**Thématique : Classification binaire, Machine Learning et MLOps**  
**Équipe : Naura, Matthieu , pedro et Wilfrid**