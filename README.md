# Application Streamlit : location rapide

## Installation
    pip install -r requirements.txt

## Données
Place `immobilier_propre.csv` dans le dossier `data/` (à créer à côté de `app.py`).

## Lancement
    streamlit run app.py

Au premier lancement, les modèles sont entraînés puis sauvegardés dans `models/`
(`logit.joblib`, `xgboost.joblib`, `metadata.json`, `test_scores.joblib`, `reference_sample.joblib`).
Aux lancements suivants, ils sont simplement rechargés. Pour réentraîner : supprimer le dossier `models/`
ou lancer `python train_models.py`.

Le journal d'audit du simulateur est enregistré dans `logs/audit_log.csv`.
