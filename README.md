# Data Analysis & EDA — Iris Flower Dataset

**Author:** Vishwajeet — AI & Data Science Intern, Horizon TechX

## Objective
Perform exploratory data analysis (EDA) on a dataset: clean the data,
summarise it with descriptive statistics, visualise distributions and
relationships, analyse correlations, and report concrete insights.

## Dataset
The classic **Iris flower dataset** (Fisher, 1936) — 150 flowers, 4
measurements (sepal length/width, petal length/width in cm) and 3 species
(setosa, versicolor, virginica). It is loaded from scikit-learn's bundled
copy and exported to `data/iris.csv`, so the project runs fully offline.

## Tools & Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## How to Run
```bash
pip install -r requirements.txt
python eda_analysis.py
```
This regenerates `data/iris.csv`, all charts in `outputs/`, the summary
statistics CSV, and the insights report `outputs/REPORT.md`.

## What the Analysis Does
1. Loads the dataset and exports it to CSV.
2. Data cleaning — checks missing values (0 found) and duplicates
   (1 exact duplicate removed → 149 rows analysed).
3. Descriptive statistics (mean, std, quartiles, min/max).
4. Six visualisations: species count, measurement distributions,
   box plots, petal-length violin plot, petal scatter plot, and a
   correlation heatmap.
5. Writes an insights report with numbers computed from the actual data.

## Key Results / Insights
- Average petal length grows clearly by species: setosa **1.46 cm**,
  versicolor **4.26 cm**, virginica **5.56 cm**.
- **Setosa is perfectly separable on petal length alone** — its longest
  petal is 1.9 cm while the shortest non-setosa petal is 3.0 cm.
- Versicolor and virginica overlap in petal length (3.0–5.1 cm vs
  4.5–6.9 cm), so a classifier needs more than one feature for them.
- Petal length and petal width are strongly correlated (**r = 0.96**).
- Sepal length and sepal width are only weakly negatively correlated
  (**r = -0.12**).
- Setosa has the widest sepals on average (3.43 cm) despite the smallest
  petals — a useful extra classification signal.

Full details: see [`outputs/REPORT.md`](outputs/REPORT.md).

## Project Structure
```
HorizonTechX_Data-Analysis-EDA/
├── eda_analysis.py          # main analysis script
├── requirements.txt
├── data/
│   └── iris.csv             # exported dataset
└── outputs/
    ├── REPORT.md            # written insights report
    ├── summary_statistics.csv
    └── 01–06 *.png          # six charts
```
