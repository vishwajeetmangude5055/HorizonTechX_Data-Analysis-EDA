# EDA Report — Iris Flower Dataset

**Author:** Vishwajeet — AI & Data Science Intern, Horizon TechX

## 1. Dataset
- Source: Iris dataset (Fisher, 1936), loaded from scikit-learn's bundled
  copy and exported to `data/iris.csv`.
- Size after cleaning: **149 rows × 5 columns**
  (4 measurements in cm + species label).
- Species balance: setosa = 50, versicolor = 50, virginica = 49
  — essentially balanced (50 flowers per species before de-duplication).

## 2. Data Cleaning
- Missing values found: **0**
- Duplicate rows found: **1**
- Rows before cleaning: 150 → after cleaning: 149
- One exact duplicate row was found and removed; there were no missing
  values. The cleaning step stays in the pipeline so the same code also
  works on messier real-world data.

## 3. Average Measurements per Species (cm)

| species | sepal_length_cm | sepal_width_cm | petal_length_cm | petal_width_cm |
|---|---|---|---|---|
| setosa | 5.01 | 3.43 | 1.46 | 0.25 |
| versicolor | 5.94 | 2.77 | 4.26 | 1.33 |
| virginica | 6.60 | 2.98 | 5.56 | 2.03 |

## 4. Key Insights
1. **Petal measurements separate the species best.** Average petal length
   grows clearly from setosa (1.46 cm) to
   versicolor (4.26 cm) to virginica
   (5.56 cm).
2. **Setosa is linearly separable on petal length alone:** the longest
   setosa petal is 1.9 cm, while the shortest non-setosa petal is
   3.0 cm — there is no overlap at all.
3. **Versicolor and virginica overlap** in petal length
   (versicolor 3.0–5.1 cm, virginica 4.5–6.9 cm),
   so a classifier needs more than one feature to tell them apart reliably.
4. **Petal length and petal width are strongly correlated**
   (r = 0.96): longer petals are almost always wider petals.
5. **Sepal length and sepal width are weakly negatively correlated**
   (r = -0.12), so sepal shape varies more independently.
6. **Setosa has the widest sepals on average**
   (3.43 cm) despite having the smallest
   petals — a useful extra signal for classification.

## 5. Charts Generated
- `outputs/01_species_count.png`
- `outputs/02_distributions.png`
- `outputs/03_boxplots.png`
- `outputs/04_petal_length_violin.png`
- `outputs/05_petal_scatter.png`
- `outputs/06_correlation_heatmap.png`

## 6. Conclusion
Petal length and petal width carry most of the information for identifying
the species. A simple machine-learning model (e.g. logistic regression or
k-NN) trained on these four measurements should classify setosa perfectly
and versicolor/virginica with very high accuracy.
