# 🏎️ Formula 1 Data Analysis & Machine Learning

> **Full end-to-end data science project** — data cleaning, exploratory analysis, interactive dashboards, and predictive machine learning models applied to 75 years of Formula 1 racing data (Ergast Motor Racing Database).

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-darkgrid-4C72B0)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📌 Project Overview

This project performs a comprehensive analysis of Formula 1 race data spanning from the **1950 season through 2024**, covering 1,125 races, 861 drivers, 212 constructors, and 77 circuits across the globe.

The pipeline is structured in three independent scripts that can be run sequentially or all at once:

| Script | Purpose |
|--------|---------|
| `01_data_cleaning.py` | Load, validate, clean and merge all raw CSVs |
| `02_eda_dashboards.py` | 12 publication-quality exploratory dashboards |
| `03_predictive_analysis.py` | ML models — classification + regression + probability analysis |
| `run_all.py` | Execute the full pipeline in order |

---

## 📂 Dataset

**Source:** [Ergast Motor Racing Database](http://ergast.com/mrd/) — a free, open API/dataset for Formula 1 data.

| File | Description | Rows |
|------|-------------|------|
| `results.csv` | Race finishing positions, points, lap counts | 26,759 |
| `lap_times.csv` | Individual lap times for every driver in every race | 589,081 |
| `pit_stops.csv` | Pit stop events with duration and lap number | 11,371 |
| `qualifying.csv` | Q1 / Q2 / Q3 qualifying times | 10,494 |
| `drivers.csv` | Driver profiles — DOB, nationality, career number | 861 |
| `constructors.csv` | Team names and nationalities | 212 |
| `races.csv` | Race calendar with dates and circuit references | 1,125 |
| `circuits.csv` | Circuit names, locations, coordinates, altitude | 77 |
| `driver_standings.csv` | Season standings snapshot after each race | 34,863 |
| `constructor_standings.csv` | Constructor championship standings | 13,391 |
| `status.csv` | Race retirement reason codes | 139 |

---

## 🧹 Data Cleaning Highlights (`01_data_cleaning.py`)

- Replaced Ergast's `\N` null sentinel with proper `NaN` across all files
- Parsed qualifying times from `M:SS.mmm` strings to float seconds
- Converted race milliseconds to minutes for human-readable durations
- Removed pit stop outliers (< 1 s or > 5 min — likely safety car anomalies)
- Removed lap times outside the 30 s – 10 min range (data entry errors)
- Parsed all date columns to `datetime64`
- Built a **master results table** (26,759 rows) by merging 7 tables on their foreign keys
- Engineered binary flags: `finished`, `podium`, `winner`

---

## 📊 Exploratory Dashboards (`02_eda_dashboards.py`)

All plots use a dark F1-inspired theme (F1 red `#E8002D`, dark background `#15151E`).

### Plot Gallery

| # | File | Description |
|---|------|-------------|
| 01 | `01_alltime_driver_points.png` | **All-Time Driver Points Leaders** — horizontal bar chart of top 15 drivers by total championship points since 2009. Hamilton dominates with over 4,500 points. |
| 02 | `02_constructor_wins.png` | **Constructor Race Wins** — bar chart ranking the top 12 constructors by total victories. Mercedes, Ferrari and Red Bull lead the all-time standings. |
| 03 | `03_team_dominance_timeline.png` | **Constructor Points Timeline** — multi-line chart showing how the top 6 teams' total points evolved season by season, revealing dominant eras (Ferrari 2000–2004, Red Bull 2010–2013, Mercedes 2014–2021, Red Bull again 2022–2024). |
| 04 | `04_grid_vs_finish_heatmap.png` | **Grid vs. Finish Position Heatmap** — 20×20 heatmap showing how often each starting position translates into each finishing position. The diagonal confirms strong grid advantage; off-diagonal cells reveal overtaking hotspots. |
| 05 | `05_pit_stop_analysis.png` | **Pit Stop Analysis** — violin plot of stop duration distributions (left) + fastest average pit circuit ranking (right). Reveals that modern pit stops cluster tightly around 2.5 s. |
| 06 | `06_driver_nationalities.png` | **Driver Nationalities** — bar chart of the top 12 nationalities of F1 drivers, with British drivers historically the most represented. |
| 07 | `07_season_*_points_progression.png` | **Cumulative Season Points** — one chart per season (2021–2023) showing the championship battle race-by-race for the top 5 drivers. Highlights Verstappen's dominance in 2022 and 2023. |
| 08 | `08_qualifying_vs_race.png` | **Qualifying vs. Race Position (Hexbin)** — density hexbin plot quantifying the qualifying-to-race conversion. Shows strong correlation at P1 (pole wins ~42% of races) with increasing variance deeper in the grid. |
| 09 | `09_fastest_lap_speed_trend.png` | **Fastest Lap Speed Trend** — filled area chart tracking both maximum and average fastest lap speeds across seasons. Shows the measurable performance gain from aerodynamic and power unit regulation changes. |
| 10 | `10_dnf_reasons.png` | **DNF Retirement Reasons** — horizontal bar chart of the top 12 reasons drivers fail to finish. Engine failures and accidents lead historically; reliability has improved markedly in the hybrid era. |
| 11 | `11_lap_time_by_circuit.png` | **Lap Time Distribution by Circuit** — box plots of all lap times at the 8 most-raced circuits, exposing how track length and layout drive baseline lap times from ~65 s (Monaco) to ~90 s (Spa). |
| 12 | `12_circuits_world_map.png` | **Circuits World Map** — geographic scatter plot where bubble size encodes total races held. Highlights Europe's historical density and the growth of Asian and American rounds. |

---

## 🤖 Machine Learning Models (`03_predictive_analysis.py`)

### Task 1 — Podium Prediction (Binary Classification)

**Goal:** Predict whether a driver will finish in the top 3 (podium).

**Features used:**
- `grid` — starting position
- `driver_avg_pts_rolling` — driver's rolling average points over last 5 races (lag-shifted to prevent leakage)
- `cons_avg_pts_rolling` — constructor's rolling average points
- `circuit_enc` — circuit identity (label-encoded)
- `constructor_enc` — team identity
- `driver_enc` — driver identity
- `year`, `round` — temporal context
- `alt` — circuit altitude

**Models & Results:**

| Model | Test AUC | CV AUC (5-fold) |
|-------|----------|-----------------|
| Logistic Regression | 0.8828 | 0.8785 |
| **Random Forest** | **0.8930** | **0.8877** |
| Gradient Boosting | 0.8905 | 0.8845 |

> **Random Forest** achieves the best AUC of **0.893**, meaning it correctly separates podium finishers from non-podium finishers 89% of the time.

**Key visualizations:**
- `13_roc_and_confusion_matrix.png` — ROC curves for all three models + confusion matrix of the best model
- `14_feature_importance_rf.png` — Feature importance scores from Random Forest
- `15_model_comparison_auc.png` — Side-by-side CV vs. test AUC for all models

### Task 2 — Points Prediction (Regression)

**Goal:** Predict the exact championship points a driver scores in a given race.

| Model | Test MAE | Test R² |
|-------|----------|---------|
| Ridge Regression | 2.117 | 0.559 |
| **Gradient Boosting** | **1.940** | **0.584** |

> The Gradient Boosting regressor achieves an **R² of 0.584** — explaining 58% of the variance in points scored. The remaining variance comes from race incidents, safety car periods, and weather — factors not present in the dataset.

**Key visualizations:**
- `16_regression_actual_vs_predicted.png` — Actual vs. predicted scatter + residual distribution
- `17_feature_importance_gbt_regression.png` — GBT feature importances for regression task

### Task 3 — Grid-to-Win Probability Analysis

**Goal:** Quantify empirically how grid position translates to race wins.

| Grid | Win Probability |
|------|----------------|
| P1 (Pole) | **42.3%** |
| P2 | 23.8% |
| P3 | 12.1% |
| P4 | 6.0% |
| P5+ | < 5% |

> A pole position is worth more than all other grid positions combined. Starting from P6 or lower drops win probability below 4%.

**Visualization:** `18_grid_win_probability.png`

---

## 🗂️ Repository Structure

```
F1_Analysis/
├── data/                          # Cleaned & merged CSVs (generated)
│   ├── master_results.csv         # 26,759-row unified race results table
│   ├── qualifying_race.csv        # Qualifying + race outcome joined
│   ├── pit_stops_clean.csv        # Pit stop data with outliers removed
│   ├── lap_times_clean.csv        # 588k lap times, validated
│   ├── circuits_clean.csv
│   └── drivers_clean.csv
├── outputs/
│   └── plots/                     # 18 PNG plots (generated)
├── 01_data_cleaning.py
├── 02_eda_dashboards.py
├── 03_predictive_analysis.py
├── run_all.py
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Run the full pipeline

```bash
# Option A — full pipeline in one command
python run_all.py

# Option B — step by step
python 01_data_cleaning.py
python 02_eda_dashboards.py
python 03_predictive_analysis.py
```

> **Note:** Raw CSVs must be placed in `D:\João Vitor\Documents\DataSets\F1\` (or update `RAW_PATH` in `01_data_cleaning.py`).

---

## 🔍 Key Insights

1. **Pole position wins 42% of races** — the single most predictive variable in F1.
2. **Rolling driver performance is the strongest ML feature**, outweighing constructor identity — individual talent matters more than machinery in the recent scoring system.
3. **Mercedes dominated 2014–2021** with the largest per-season points gap of any team in the hybrid era.
4. **Engine failure was the #1 DNF cause** historically; reliability improved dramatically post-2014 hybrid regulations.
5. **Circuit altitude** has a measurable effect on both engine performance and qualifying lap times.
6. **Random Forest (AUC 0.893)** is the best model for podium prediction — tree ensembles handle the non-linear interaction between driver skill and grid position better than linear models.

---

## 🛠️ Technologies

| Category | Tools |
|----------|-------|
| Data wrangling | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Machine Learning | `scikit-learn` (Logistic Regression, Random Forest, Gradient Boosting, Ridge) |
| Language | Python 3.12 |

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

## 🙋 Author

**João Vitor** — Data Analysis & Machine Learning Portfolio  
[LinkedIn](https://www.linkedin.com/in/) | [GitHub](https://github.com/vitorjoaom)

> *This project was built as a portfolio piece demonstrating end-to-end data science skills: ETL, EDA, statistical visualization, and supervised machine learning.*
