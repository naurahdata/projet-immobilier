from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# 1. Lire le fichier nettoyé
df = pd.read_csv("data/processed/immobilier_nettoye.csv")

# 2. Créer la variable cible : 1 si loué en moins de 30 jours, sinon 0
df["location_rapide"] = (df["delai_location_jours"] < 30).astype(int)

# 3. Créer le loyer au m² et comparer au prix médian de la ville
df["loyer_m2"] = df["loyer_mensuel_kfcfa"] / df["surface_m2"]
df["prix_relatif"] = df["loyer_m2"] / df.groupby(["type_bien", "ville"])["loyer_m2"].transform("median")

# Remplacer les cases vides du nombre de pièces par la médiane
df["nb_pieces"] = df["nb_pieces"].fillna(df["nb_pieces"].median())

# 4. Choisir les variables et transformer les textes en 0 et 1
num = ["surface_m2", "nb_pieces", "distance_centre_km", "prix_relatif"]
cat = ["ville", "type_bien", "etat_bien", "groupe_ou_forage", "acces_route_bitumee"]

X = pd.get_dummies(df[num + cat], columns=cat, drop_first=True, dtype=float)
y = df["location_rapide"]

# 5. Couper la base en 75% pour apprendre et 25% pour tester
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# 6. Créer et entraîner le modèle XGBoost
xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, random_state=42)
xgb.fit(X_train, y_train)

# 7. Calculer les notes du modèle sur les données de test
proba = xgb.predict_proba(X_test)[:, 1]
pred = (proba >= 0.50).astype(int)

print("AUC XGBoost :", round(roc_auc_score(y_test, proba), 4))
print("Accuracy    :", round(accuracy_score(y_test, pred), 4))
print("F1-score    :", round(f1_score(y_test, pred), 4))

# 8. Enregistrer le modèle et le graphique des variables importantes
Path("models").mkdir(exist_ok=True)
Path("outputs/modelisation").mkdir(parents=True, exist_ok=True)

joblib.dump(xgb, "models/xgboost_model.joblib")

imp = pd.Series(xgb.feature_importances_, index=X.columns).sort_values()
imp.tail(10).plot.barh(color="steelblue")
plt.title("Les 10 variables les plus importantes (XGBoost)")
plt.tight_layout()
plt.savefig("outputs/modelisation/xgboost_importance.png")
plt.close()