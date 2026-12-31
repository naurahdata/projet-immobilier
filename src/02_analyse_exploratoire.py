"""
POINT 3 — STATISTIQUES DESCRIPTIVES ET ANALYSE EXPLORATOIRE
Prérequis : exécuter d'abord 01_audit_nettoyage.py.
Commande : python 02_analyse_exploratoire.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu, ttest_ind

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "processed" / "immobilier_nettoye.csv"
OUT = ROOT / "outputs" / "eda"
OUT.mkdir(parents=True, exist_ok=True)
TARGET = "location_rapide"

def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close()

def main():
    if not DATA.exists():
        raise FileNotFoundError("Lancez d'abord 01_audit_nettoyage.py.")
    df = pd.read_csv(DATA)
    if TARGET not in df.columns:
        raise ValueError(f"Variable cible '{TARGET}' absente de la base.")

    print("Dimensions :", df.shape)
    print("\nRépartition de la cible :")
    print(df[TARGET].value_counts(dropna=False))
    print("\nPourcentage de la cible :")
    print((df[TARGET].value_counts(normalize=True) * 100).round(2))

    # Statistiques descriptives générales et par cible
    desc = df.describe(include="all").transpose()
    desc.to_csv(OUT / "statistiques_descriptives.csv", encoding="utf-8-sig")
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    if TARGET in numeric:
        numeric.remove(TARGET)

    numeric_analyse = [
        col for col in numeric
        if col != "delai_location_jours"
    ]
    if numeric_analyse:
        by_target = df.groupby(TARGET)[numeric_analyse].agg(
            ["count", "mean", "median", "std", "min", "max"]
        )
        by_target.to_csv(OUT / "descriptifs_par_location_rapide.csv",
                         encoding="utf-8-sig")

    # Tests de comparaison des variables numériques entre les deux groupes
    tests_num = []
    for col in numeric_analyse:
        g0 = df.loc[df[TARGET] == 0, col].dropna()
        g1 = df.loc[df[TARGET] == 1, col].dropna()
        if len(g0) >= 2 and len(g1) >= 2:
            mw = mannwhitneyu(g0, g1, alternative="two-sided")
            welch = ttest_ind(g0, g1, equal_var=False, nan_policy="omit")
            tests_num.append({
                "variable": col, "moyenne_groupe_0": g0.mean(),
                "moyenne_groupe_1": g1.mean(), "mediane_groupe_0": g0.median(),
                "mediane_groupe_1": g1.median(),
                "mann_whitney_stat": mw.statistic, "mann_whitney_p_value": mw.pvalue,
                "welch_t_stat": welch.statistic, "welch_p_value": welch.pvalue
            })
    pd.DataFrame(tests_num).to_csv(
        OUT / "tests_comparaison_numeriques.csv", index=False, encoding="utf-8-sig"
    )

    # Tableaux croisés et tests du Chi-deux
    categorical = [
    col for col in df.select_dtypes(include=["str", "category", "bool"]).columns
    if col not in [TARGET, "id_bien"]
]
    chi_results = []
    for col in categorical:
        if col == TARGET:
            continue
        table = pd.crosstab(df[col], df[TARGET])
        table.to_csv(OUT / f"tableau_croise_{col}.csv", encoding="utf-8-sig")
        if table.shape[0] > 1 and table.shape[1] > 1:
            chi2, p, dof, expected = chi2_contingency(table)
            chi_results.append({
                "variable": col, "chi2": chi2, "ddl": dof,
                "p_value": p, "effectif_min_theorique": expected.min()
            })
    pd.DataFrame(chi_results).to_csv(
        OUT / "tests_chi2_categorielles.csv", index=False, encoding="utf-8-sig"
    )

    # Graphique de la cible
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET)
    plt.title("Répartition de la variable cible")
    plt.xlabel("Location rapide (0 = non, 1 = oui)")
    plt.ylabel("Nombre de logements")
    save_plot("01_repartition_cible.png")

    # Histogrammes des variables numériques
    for i, col in enumerate(numeric):
        plt.figure(figsize=(7, 4))
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, element="step")
        plt.title(f"Distribution de {col} selon la cible")
        save_plot(f"distribution_{col}.png")

    # Boxplots par cible
    for col in numeric:
        plt.figure(figsize=(7, 4))
        sns.boxplot(data=df, x=TARGET, y=col)
        plt.title(f"{col} selon la rapidité de location")
        save_plot(f"boxplot_{col}.png")

    # Barplots des variables qualitatives
    for col in categorical:
        if col == TARGET:
            continue
        plt.figure(figsize=(9, 4))
        sns.countplot(data=df.sample(n=min(30000, len(df)), random_state=42), x=col, hue=TARGET, order=df[col].value_counts().head(15).index)
        plt.title(f"{col} selon la rapidité de location")
        plt.xticks(rotation=35, ha="right")
        save_plot(f"effectifs_{col}.png")

    # Corrélation numérique
    if len(numeric_analyse) >= 2:
        plt.figure(figsize=(10, 7))
        sns.heatmap(df[numeric_analyse + [TARGET]].corr(numeric_only=True),
                    annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Matrice de corrélation")
        save_plot("matrice_correlation.png")
        print(f"\nRésultats EDA enregistrés dans : {OUT}")
        print("Interprétation : une p-value < 0,05 suggère une différence/association "
            "statistiquement significative, sans prouver une causalité.")
    print("Pour le Chi-deux, vérifiez également les effectifs théoriques ; "
          "si beaucoup sont faibles, regroupez des modalités ou utilisez un test adapté.")

if __name__ == "__main__":
    main()
