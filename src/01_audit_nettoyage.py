"""
POINTS 1 ET 2 — AUDIT SPSS, NETTOYAGE ET CRÉATION DE VARIABLES
À lancer depuis la racine du projet :
    python 01_audit_nettoyage.py

Le fichier SPSS doit être placé dans data/raw/.
Les résultats sont écrits dans data/processed/ et outputs/.
"""
from pathlib import Path
import re
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


INPUT = ROOT / "data" / "raw" / "immobilier_location_rapide_projet2.sav"

OUT_DATA = ROOT / "data" / "processed"
OUT_REPORT = ROOT / "outputs"

OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_REPORT.mkdir(parents=True, exist_ok=True)
print("Fichier exécuté :", Path(__file__).resolve())
print("Racine détectée :", ROOT)
print("Dossier de sortie :", OUT_DATA)
NUMERIC = [
    "latitude", "longitude", "surface_m2", "nb_pieces",
    "distance_centre_km", "loyer_mensuel_kfcfa", "delai_location_jours"
]
CATEGORICAL = [
    "ville", "quartier", "type_bien", "etat_bien",
    "groupe_ou_forage", "acces_route_bitumee"
]

def normalize_text(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()
    value = re.sub(r"[_\-]+", " ", value)
    value = re.sub(r"\s+", " ", value)

    if value == "":
        return np.nan

    return value

def clean_category(series, column):
    s = series.map(normalize_text)
    if column == "ville":
        mapping = {
            "brazzaville": "Brazzaville", "brazza ville": "Brazzaville",
            "bzv": "Brazzaville", "pointe noire": "Pointe-Noire",
            "pnr": "Pointe-Noire", "dolisie": "Dolisie",
            "dolisie ": "Dolisie","dolisié": "Dolisie", "wesso": "Ouesso", "ouesso": "Ouesso"
        }
        return s.map(lambda x: mapping.get(x, x.title() if isinstance(x, str) else x))
    if column == "type_bien":
        mapping = {
            "stud": "Studio", "studio": "Studio",
            "appart": "Appartement", "appartement": "Appartement",
            "maison": "Maison_individuelle",
            "maison individuelle": "Maison_individuelle",
            "maison_individuelle": "Maison_individuelle",
            "villa": "Villa"
        }
        return s.map(lambda x: mapping.get(x, x.title() if isinstance(x, str) else x))
    if column == "etat_bien":
        mapping = {
                "neuf": "Neuf",
    "bon etat": "Bon_etat",
    "bon état": "Bon_etat",
    "bon_etat": "Bon_etat",
    "a renover": "A_renover",
    "à rénover": "A_renover",
    "a_renover": "A_renover"
        }
        return s.map(lambda x: mapping.get(x, x.title() if isinstance(x, str) else x))
    if column in ("groupe_ou_forage", "acces_route_bitumee"):
        mapping = {"oui": "Oui", "non": "Non", "yes": "Oui", "no": "Non",
                   "1": "Oui", "0": "Non"}
        return s.map(lambda x: mapping.get(x, x.title() if isinstance(x, str) else x))
    return s.map(lambda x: x.title() if isinstance(x, str) else x)

def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Base introuvable : {INPUT}\n"
            "Placez immobilier_location_rapide_projet2.sav dans data/raw/."
        )

    try:
        df = pd.read_spss(INPUT)
    except ImportError as exc:
        raise ImportError(
            "Pour lire un fichier .sav, installez pyreadstat : "
            "python -m pip install pyreadstat"
        ) from exc

    # Uniformiser les noms de colonnes
    df.columns = [str(c).strip().lower() for c in df.columns]
    print("\n=== 1. INSPECTION INITIALE ===")
    print("Dimensions :", df.shape)
    print("\nColonnes et types :\n", df.dtypes)
    print("\nAperçu :\n", df.head())
    print("\nValeurs manquantes (%) :\n",
          (df.isna().mean().mul(100).round(2)).sort_values(ascending=False))
    print("\nDoublons complets :", int(df.duplicated().sum()))
    print(">>> Début du nettoyage...")
    # Audit avant nettoyage
    audit = {
        "nombre_lignes": int(df.shape[0]),
        "nombre_colonnes": int(df.shape[1]),
        "doublons_complets": int(df.duplicated().sum()),
        "valeurs_manquantes": df.isna().sum().astype(int).to_dict(),
        "taux_manquants_pct": (df.isna().mean() * 100).round(2).to_dict(),
        "modalites_categorielles": {}
    }
    for col in CATEGORICAL:
        if col in df.columns:
            audit["modalites_categorielles"][col] = (
                df[col].astype("string").value_counts(dropna=False).to_dict()
            )

    # Suppression des doublons complets
    clean = df.drop_duplicates().copy()

    # Nettoyage des colonnes catégorielles
    for col in CATEGORICAL:
       if col in clean.columns:
        clean[col] = clean_category(clean[col], col)
    print(">>> Nettoyage catégoriel terminé")
        # Conversion des variables numériques
    for col in NUMERIC:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

    # Traitement des valeurs manifestement impossibles / extrêmes connues
    # Les valeurs suspectes sont remplacées par NaN puis imputées par la médiane.
    invalid_rules = {
        "surface_m2": lambda s: (s <= 0) | s.isin([4.0, 6.5, 1650]),
        "nb_pieces": lambda s: (s <= 0) | (s > 30),
        "distance_centre_km": lambda s: (s < 0) | s.isin([78, 95, 110]),
        "loyer_mensuel_kfcfa": lambda s: s.isin([8, 4800, 6200]),
        "latitude": lambda s: (s < -90) | (s > 90),
        "longitude": lambda s: (s < -180) | (s > 180),
        "delai_location_jours": lambda s: s < 0
    } 
    outlier_counts = {}
    for col, rule in invalid_rules.items():
        if col in clean.columns:
            mask = rule(clean[col])
            outlier_counts[col] = int(mask.sum())
            clean.loc[mask, col] = np.nan

    # Déduire la cible de la durée si elle n'est pas déjà présente.
    target = "location_rapide"
    print("\n=== VERIFICATION DE LA VARIABLE CIBLE ===")
    if target in clean.columns:
        print(clean[target].value_counts(dropna=False))
        print("Type :", clean[target].dtype)
    else:
        print("La variable location_rapide est absente.")
    if target not in clean.columns and "delai_location_jours" in clean.columns:
        clean[target] = np.where(
            clean["delai_location_jours"].notna(),
            (clean["delai_location_jours"] < 30).astype(int),
            np.nan
        )
    elif target in clean.columns:
        valeurs = (
            clean[target]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        correspondance = valeurs.map({
            "loue en < 30 jours": 1,
            "delai >= 30 jours": 0
        })

        valeurs_numeriques = pd.to_numeric(valeurs, errors="coerce")

        clean[target] = correspondance.fillna(valeurs_numeriques)

        clean.loc[~clean[target].isin([0, 1]), target] = np.nan
    # Imputation numérique par médiane, catégorielle par mode.
    for col in NUMERIC:
        if col in clean.columns:
            median = clean[col].median()
            if pd.notna(median):
                clean[col] = clean[col].fillna(median)
    for col in CATEGORICAL:
        if col in clean.columns:
            modes = clean[col].mode(dropna=True)
            if not modes.empty:
                clean[col] = clean[col].fillna(modes.iloc[0])

    # Ne jamais imputer artificiellement la cible : retirer les lignes sans cible.
    if target in clean.columns:
        clean = clean.dropna(subset=[target]).copy()
        clean[target] = clean[target].astype(int)

    # Ingénierie de variable : loyer mensuel par m².
    if {"loyer_mensuel_kfcfa", "surface_m2"}.issubset(clean.columns):
        clean["loyer_m2_kfcfa"] = (
            clean["loyer_mensuel_kfcfa"] / clean["surface_m2"].replace(0, np.nan)
        )
        clean["loyer_m2_kfcfa"] = clean["loyer_m2_kfcfa"].replace(
            [np.inf, -np.inf], np.nan
        )
        clean["loyer_m2_kfcfa"] = clean["loyer_m2_kfcfa"].fillna(
            clean["loyer_m2_kfcfa"].median()
        )

    clean_path = OUT_DATA / "immobilier_nettoye.csv"
    print(">>> Nettoyage terminé, préparation de l'enregistrement...")
    clean.to_csv(clean_path, index=False, encoding="utf-8-sig")
    with open(OUT_REPORT / "rapport_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2, default=str)

    print("\n=== 2. NETTOYAGE ===")
    print("Valeurs suspectes mises en manquantes :", outlier_counts)
    print("Dimensions après nettoyage :", clean.shape)
    print("Valeurs manquantes restantes :\n", clean.isna().sum())
    print(f"\nBase nettoyée enregistrée : {clean_path}")
    print(f"Rapport d'audit enregistré : {OUT_REPORT / 'rapport_audit.json'}")
    print("\nÀ vérifier : les seuils de valeurs extrêmes sont des règles de contrôle "
          "à confirmer avec le contexte métier.")

if __name__ == "__main__":
    main()
