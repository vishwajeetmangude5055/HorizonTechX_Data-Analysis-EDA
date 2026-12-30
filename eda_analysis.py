"""
Data Analysis & Exploratory Data Analysis (EDA)
================================================
Horizon TechX Internship — AI & Data Science Domain

Dataset : Iris flower dataset (Fisher, 1936), loaded from scikit-learn's
          bundled copy and exported to data/iris.csv so the project is
          fully reproducible offline.
Goal    : Clean the data, summarise it with descriptive statistics,
          visualise distributions and relationships, study correlations,
          and write up concrete insights in outputs/REPORT.md.

Run     : python eda_analysis.py
Outputs : data/iris.csv, outputs/*.png (6 charts), outputs/REPORT.md,
          outputs/summary_statistics.csv
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts to files without needing a display
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
FEATURES = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]


def load_dataset() -> pd.DataFrame:
    """Load the Iris dataset from scikit-learn and save a CSV copy."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = FEATURES + ["species_code"]
    df["species"] = df["species_code"].map(dict(enumerate(iris.target_names)))
    df = df.drop(columns=["species_code"])
    df.to_csv(DATA_DIR / "iris.csv", index=False)
    return df


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Check for missing values and duplicates; return cleaned frame + log."""
    log = {
        "rows_before": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    log["rows_after"] = len(df)
    return df, log


def make_charts(df: pd.DataFrame) -> list[str]:
    """Create six charts and return their file names."""
    charts = []

    # 1) Class balance — how many flowers of each species?
    plt.figure(figsize=(7, 4.5))
    sns.countplot(data=df, x="species", hue="species", legend=False)
    plt.title("Number of Flowers per Species")
    plt.xlabel("Species")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_species_count.png", dpi=150)
    plt.close()
    charts.append("01_species_count.png")

    # 2) Distributions of all four measurements
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.flat, FEATURES):
        sns.histplot(data=df, x=col, hue="species", kde=True, ax=ax, alpha=0.6)
        ax.set_title(col.replace("_", " ").title())
    fig.suptitle("Distribution of Measurements by Species", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_distributions.png", dpi=150)
    plt.close()
    charts.append("02_distributions.png")

    # 3) Box plots — spread and outliers per species
    melted = df.melt(id_vars="species", value_vars=FEATURES,
                     var_name="measurement", value_name="cm")
    plt.figure(figsize=(10, 5.5))
    sns.boxplot(data=melted, x="measurement", y="cm", hue="species")
    plt.title("Measurement Spread by Species (Box Plot)")
    plt.xlabel("Measurement")
    plt.ylabel("Centimetres")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_boxplots.png", dpi=150)
    plt.close()
    charts.append("03_boxplots.png")

    # 4) Violin plot — petal length shape per species
    plt.figure(figsize=(7, 4.5))
    sns.violinplot(data=df, x="species", y="petal_length_cm",
                   hue="species", legend=False, inner="quartile")
    plt.title("Petal Length Distribution by Species")
    plt.xlabel("Species")
    plt.ylabel("Petal Length (cm)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_petal_length_violin.png", dpi=150)
    plt.close()
    charts.append("04_petal_length_violin.png")

    # 5) Scatter — petal length vs petal width (classic species separator)
    plt.figure(figsize=(7.5, 5))
    sns.scatterplot(data=df, x="petal_length_cm", y="petal_width_cm",
                    hue="species", s=70, alpha=0.85)
    plt.title("Petal Length vs Petal Width")
    plt.xlabel("Petal Length (cm)")
    plt.ylabel("Petal Width (cm)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_petal_scatter.png", dpi=150)
    plt.close()
    charts.append("05_petal_scatter.png")

    # 6) Correlation heatmap between numeric features
    plt.figure(figsize=(7, 5.5))
    corr = df[FEATURES].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, square=True)
    plt.title("Correlation Between Measurements")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_correlation_heatmap.png", dpi=150)
    plt.close()
    charts.append("06_correlation_heatmap.png")

    return charts


def write_report(df: pd.DataFrame, log: dict, charts: list[str]) -> str:
    """Build the insights report from the actual computed numbers."""
    stats = df.groupby("species")[FEATURES].mean().round(2)
    corr = df[FEATURES].corr(numeric_only=True)
    petal_corr = corr.loc["petal_length_cm", "petal_width_cm"]
    sepal_corr = corr.loc["sepal_length_cm", "sepal_width_cm"]
    counts = df["species"].value_counts()
    # How cleanly does petal length alone separate setosa?
    setosa_max = df.loc[df.species == "setosa", "petal_length_cm"].max()
    others_min = df.loc[df.species != "setosa", "petal_length_cm"].min()
    # Versicolor vs virginica overlap in petal length
    vers = df.loc[df.species == "versicolor", "petal_length_cm"]
    virg = df.loc[df.species == "virginica", "petal_length_cm"]

    header = "| species | " + " | ".join(FEATURES) + " |"
    divider = "|" + "---|" * (len(FEATURES) + 1)
    rows = [
        f"| {species} | " + " | ".join(f"{stats.loc[species, c]:.2f}" for c in FEATURES) + " |"
        for species in stats.index
    ]
    stats_md = "\n".join([header, divider, *rows])
    report = f"""# EDA Report — Iris Flower Dataset

**Author:** Vishwajeet — AI & Data Science Intern, Horizon TechX

## 1. Dataset
- Source: Iris dataset (Fisher, 1936), loaded from scikit-learn's bundled
  copy and exported to `data/iris.csv`.
- Size after cleaning: **{log['rows_after']} rows × 5 columns**
  (4 measurements in cm + species label).
- Species balance: {', '.join(f"{k} = {v}" for k, v in counts.items())}
  — essentially balanced (50 flowers per species before de-duplication).

## 2. Data Cleaning
- Missing values found: **{log['missing_values']}**
- Duplicate rows found: **{log['duplicate_rows']}**
- Rows before cleaning: {log['rows_before']} → after cleaning: {log['rows_after']}
- One exact duplicate row was found and removed; there were no missing
  values. The cleaning step stays in the pipeline so the same code also
  works on messier real-world data.

## 3. Average Measurements per Species (cm)

{stats_md}

## 4. Key Insights
1. **Petal measurements separate the species best.** Average petal length
   grows clearly from setosa ({stats.loc['setosa', 'petal_length_cm']} cm) to
   versicolor ({stats.loc['versicolor', 'petal_length_cm']} cm) to virginica
   ({stats.loc['virginica', 'petal_length_cm']} cm).
2. **Setosa is linearly separable on petal length alone:** the longest
   setosa petal is {setosa_max} cm, while the shortest non-setosa petal is
   {others_min} cm — there is no overlap at all.
3. **Versicolor and virginica overlap** in petal length
   (versicolor {vers.min()}–{vers.max()} cm, virginica {virg.min()}–{virg.max()} cm),
   so a classifier needs more than one feature to tell them apart reliably.
4. **Petal length and petal width are strongly correlated**
   (r = {petal_corr:.2f}): longer petals are almost always wider petals.
5. **Sepal length and sepal width are weakly negatively correlated**
   (r = {sepal_corr:.2f}), so sepal shape varies more independently.
6. **Setosa has the widest sepals on average**
   ({stats.loc['setosa', 'sepal_width_cm']} cm) despite having the smallest
   petals — a useful extra signal for classification.

## 5. Charts Generated
{chr(10).join(f"- `outputs/{c}`" for c in charts)}

## 6. Conclusion
Petal length and petal width carry most of the information for identifying
the species. A simple machine-learning model (e.g. logistic regression or
k-NN) trained on these four measurements should classify setosa perfectly
and versicolor/virginica with very high accuracy.
"""
    (OUTPUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")
    return report


def main() -> None:
    print("=" * 60)
    print("Horizon TechX — Data Analysis & EDA (Iris Dataset)")
    print("=" * 60)

    df = load_dataset()
    print(f"\nLoaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df.head().to_string(index=False))

    df, log = clean_data(df)
    print(f"\nCleaning: missing={log['missing_values']}, "
          f"duplicates={log['duplicate_rows']}, rows {log['rows_before']} -> {log['rows_after']}")

    print("\nDescriptive statistics:")
    summary = df[FEATURES].describe().round(2)
    print(summary.to_string())
    summary.to_csv(OUTPUT_DIR / "summary_statistics.csv")

    print("\nMean measurements per species:")
    print(df.groupby("species")[FEATURES].mean().round(2).to_string())

    print("\nCorrelation matrix:")
    print(df[FEATURES].corr(numeric_only=True).round(2).to_string())

    charts = make_charts(df)
    print(f"\nCharts saved to outputs/: {', '.join(charts)}")

    write_report(df, log, charts)
    print("Insights report saved to outputs/REPORT.md")
    print("\nDone.")


if __name__ == "__main__":
    main()
