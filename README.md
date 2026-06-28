# Formula 1 — Data Analysis & Machine Learning (1950–2024)

> End-to-end data science project: ETL pipeline, exploratory data analysis, statistical dashboards, and supervised machine learning applied to 75 years of Formula 1 racing data.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-darkgrid-4C72B0)
![NumPy](https://img.shields.io/badge/NumPy-1.x-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557C)
![License](https://img.shields.io/badge/license-MIT-brightgreen)

---

## 📌 Project Summary

| Metric | Value |
|--------|-------|
| Raw records processed | **26,759** race results + **589,081** lap times |
| Dataset time span | **1950 – 2024** (75 seasons) |
| Circuits analyzed | **77** across 5 continents |
| Drivers & constructors | **861** drivers · **212** teams |
| Visualizations generated | **18** publication-quality plots |
| Best classification AUC | **0.8930** (Random Forest — podium prediction) |
| Best regression R² | **0.584** (Gradient Boosting — points prediction) |
| Best regression MAE | **1.94 pts** (out of a 0–26 pt scale) |

**Keywords:** `data science` · `machine learning` · `EDA` · `feature engineering` · `classification` · `regression` · `random forest` · `gradient boosting` · `scikit-learn` · `pandas` · `seaborn` · `sports analytics` · `Formula 1` · `python portfolio`

---

## 🎯 Business Questions Answered

1. **Which drivers and constructors dominate F1 historically and in the modern era?**
2. **How strongly does starting grid position predict race outcome?** — Pole wins 42.3% of races; starting P6+ drops that below 4%.
3. **Can we predict a podium finish before the race starts?** — Yes, with AUC 0.893 using 9 pre-race features.
4. **What is the most common reason a driver fails to finish?** — Engine failure, historically; accidents in the aerodynamic era.
5. **How have car speeds and lap times evolved across regulations changes?**
6. **Which team era was the most dominant?** — Mercedes 2014–2021; Red Bull 2010–2013 and 2022–2024.

---

## 📂 Dataset — Ergast Motor Racing Database

**Source:** [Ergast Developer API](http://ergast.com/mrd/) — open, free, CC BY 4.0.

| File | Rows | Description |
|------|------|-------------|
| `results.csv` | 26,759 | Race-level finishing position, points, laps completed, fastest lap speed |
| `lap_times.csv` | 589,081 | Per-driver per-lap times in milliseconds for every race |
| `pit_stops.csv` | 11,371 | Pit stop events: lap number, duration (seconds), total milliseconds |
| `qualifying.csv` | 10,494 | Q1, Q2, Q3 times in `M:SS.mmm` format |
| `drivers.csv` | 861 | Driver profiles: nationality, date of birth, permanent number |
| `constructors.csv` | 212 | Team names and nationalities |
| `races.csv` | 1,125 | Season, round, circuit, date for every race |
| `circuits.csv` | 77 | Name, GPS coordinates, altitude (metres) |
| `driver_standings.csv` | 34,863 | Championship standings snapshot after each race |
| `constructor_standings.csv` | 13,391 | Constructor championship progression |
| `status.csv` | 139 | Retirement reason lookup (engine, accident, collision, etc.) |

---

## 🧹 Data Cleaning Pipeline (`01_data_cleaning.py`)

**Problem:** The Ergast CSV export encodes nulls as the literal string `\N`, mixes numeric and string columns, and stores all time values as formatted strings.

**Solutions applied:**

| Issue | Action |
|-------|--------|
| `\N` null sentinel in 14 files | Replaced globally via `na_values=["\\N"]` on load |
| Qualifying times as `"1:26.572"` | Custom parser converts to `86.572` seconds (float) |
| Race times as `"1:34:50.616"` | Converted to milliseconds → minutes (float) |
| Pit stop outliers (< 1 s, > 300 s) | Dropped — likely safety car or data entry errors |
| Lap time outliers (< 30 s, > 10 min) | Dropped — 626 rows removed from 589,081 |
| `drivers.number` and `drivers.code` | 93% null (historically unnumbered drivers) — retained as-is, not used as features |
| Categorical columns for ML | `LabelEncoder` applied to circuit, constructor, driver |

**Output:** A single 26,759-row **master results table** joining 7 tables plus three engineered binary flags:

```
finished = (status == "Finished")
podium   = (positionOrder <= 3)
winner   = (positionOrder == 1)
```

---

## 📊 Exploratory Analysis & Dashboards (`02_eda_dashboards.py`)

All 18 plots use a custom dark F1 theme (`#15151E` background, `#E8002D` red accent).

### Dashboard Descriptions

**`01_alltime_driver_points.png` — All-Time Driver Points Leaders**
Horizontal bar chart of the top 15 drivers ranked by career championship points (post-2009 scoring system). Lewis Hamilton leads with **4,539 pts**, followed by Max Verstappen (**2,586 pts** and rising) and Sebastian Vettel (**3,098 pts**). Highlights the scoring inflation introduced in 2010 (additional points positions) and 2019 (fastest lap bonus point).

**`02_constructor_wins.png` — Constructor Race Wins**
Bar chart of total race victories per team (all-time). Ferrari leads historically with the most wins; Mercedes dominated the 2014–2021 hybrid era with 8 consecutive Constructors' Championships. Red Bull has the highest win rate in recent seasons.

**`03_team_dominance_timeline.png` — Team Dominance by Season**
Multi-line chart of total points per season for the top 6 constructors. Clearly shows four distinct dominant eras: Ferrari (2000–2004), Brawn/Red Bull (2009–2013), Mercedes (2014–2021), and Red Bull's return (2022–2024). The 2021 season stands out as the closest title fight in the hybrid era.

**`04_grid_vs_finish_heatmap.png` — Grid vs. Finishing Position Heatmap**
20×20 heatmap where colour intensity encodes how often grid position X produced finishing position Y across all 1,125 races. The main diagonal confirms a strong grid advantage; the off-diagonal spread quantifies the probability of overtaking. P1–P3 starters finish in the top 3 in **~55%** of races.

**`05_pit_stop_analysis.png` — Pit Stop Strategy Analysis**
Left: violin plot of all pit stop durations showing the distribution tightened from a wide range (3–6 s) pre-2012 to a narrow cluster around **2.2–2.8 s** in the modern era after the introduction of regulation pit equipment. Right: top 10 circuits ranked by lowest average pit stop time, revealing track-specific pit lane entry speeds as a confounding factor.

**`06_driver_nationalities.png` — Driver Nationalities**
Bar chart of the top 12 nationalities represented in F1. British drivers are the most represented (**164 drivers**), followed by American and Italian. The chart reflects F1's European roots and its gradual globalisation.

**`07_season_*_points_progression.png` — Championship Battle (2021–2023)**
Cumulative points line charts for the top 5 drivers in each of the three most recent complete seasons. The 2021 chart (Verstappen vs. Hamilton) shows a lead exchange 7 times throughout the season — the tightest title fight since 2010. The 2022 and 2023 charts show Verstappen extending his lead by mid-season without a serious challenge.

**`08_qualifying_vs_race.png` — Qualifying vs. Race Conversion (Hexbin)**
Hexagonal density plot comparing qualifying position to race finish position across all 10,494 qualifying records. The heaviest hexagons cluster on the diagonal (pole → win, P2 → P2), but substantial scatter below the line shows net overtakers vs. above-the-line shows position loss. Pearson correlation between quali and finish position: **r = 0.71**.

**`09_fastest_lap_speed_trend.png` — Fastest Lap Speed Trend**
Filled area chart showing annual max and mean fastest lap speeds (km/h). Notable inflection points: 2009 (major aero overhaul dropped speeds), 2014 (hybrid introduction), 2017 (wider tyres and cars, speeds recovered to pre-2009 levels), 2022 (new ground-effect regulations). Max fastest lap reached **372.5 km/h** (Monza straight-line speed reference in lap data).

**`10_dnf_reasons.png` — Race Retirement (DNF) Analysis**
Horizontal bar of the top 12 retirement causes across all 26,759 race entries. **Engine failure** accounts for the largest single cause historically. Post-2014 hybrid reliability improvements are visible: engine DNFs fell by ~60% after the introduction of the power unit formula. **Collision** and **accident** rates have remained relatively stable.

**`11_lap_time_by_circuit.png` — Lap Time Distribution per Circuit**
Box plots of all validated lap times at the 8 most-raced circuits. Monaco (street circuit, ~72 s median) vs. Monza (low-downforce, ~82 s median despite much higher speeds) illustrates how track layout — not raw speed — sets lap time baselines. Box width encodes consistency; Spa and Silverstone show the widest spreads due to variable weather.

**`12_circuits_world_map.png` — Circuits World Map**
Geographic scatter plot where bubble size is proportional to total races held. Europe's density (Monza, Silverstone, Spa, Monaco, Hockenheim) dominates; newer Asian (Bahrain, Singapore, Abu Dhabi) and American (COTA, Miami, Las Vegas) venues appear at smaller bubble sizes, reflecting their recent addition to the calendar.

---

## 🤖 Machine Learning Pipeline (`03_predictive_analysis.py`)

### Feature Engineering

All ML features use **lag-shifted rolling windows** to prevent data leakage — past performance is computed only from races prior to the current one:

```python
# 5-race rolling average points — shifted 1 race to avoid leakage
driver_avg_pts_rolling = points.shift(1).rolling(5, min_periods=1).mean()
cons_avg_pts_rolling   = points.shift(1).rolling(5, min_periods=1).mean()
```

| Feature | Type | Description |
|---------|------|-------------|
| `grid` | int | Starting position (1–20) |
| `driver_avg_pts_rolling` | float | Driver's rolling 5-race avg points (lagged) |
| `cons_avg_pts_rolling` | float | Constructor's rolling 5-race avg points (lagged) |
| `circuit_enc` | int | Label-encoded circuit identity |
| `constructor_enc` | int | Label-encoded team identity |
| `driver_enc` | int | Label-encoded driver identity |
| `year` | int | Season year (captures regulation changes) |
| `round` | int | Race number in the season (captures calendar effects) |
| `alt` | int | Circuit altitude in metres (affects engine output) |

**Train/test split:** 80/20 stratified on `podium` label. Final dataset: **20,028 rows** after filtering for valid grid positions (1–20).

---

### Task 1 — Podium Prediction (Binary Classification)

Predict whether a driver will finish P1–P3 before the race starts.
Class imbalance: **16.9% podium rate** (naturally imbalanced — only 3 of 20 drivers finish on the podium).

| Model | Test AUC | 5-Fold CV AUC | Precision (Podium) | Recall (Podium) | F1 (Podium) |
|-------|----------|---------------|--------------------|-----------------|-------------|
| Logistic Regression | 0.8828 | 0.8785 | 0.63 | 0.40 | 0.49 |
| **Random Forest** | **0.8930** | **0.8877** | **0.65** | **0.42** | **0.51** |
| Gradient Boosting | 0.8905 | 0.8845 | 0.64 | 0.46 | 0.54 |

> **Random Forest is the best model** with Test AUC = **0.8930** and CV AUC = **0.8877** (train–test gap of only 0.005, indicating no meaningful overfitting).

**Top 3 most important features (Random Forest):**
1. `driver_avg_pts_rolling` — rolling driver form is the strongest signal
2. `cons_avg_pts_rolling` — constructor competitive level
3. `grid` — starting position (P1 alone implies 42% win probability)

**Plots generated:**
- `13_roc_and_confusion_matrix.png` — ROC curves for all 3 models + confusion matrix of best model
- `14_feature_importance_rf.png` — Gini importance scores for each feature
- `15_model_comparison_auc.png` — CV vs. test AUC grouped bar chart

---

### Task 2 — Points Scored Prediction (Regression)

Predict the exact championship points (0–26 scale) a driver scores in a race.

| Model | Test MAE | Test R² | Interpretation |
|-------|----------|---------|----------------|
| Ridge Regression | 2.117 pts | 0.559 | Explains 55.9% of variance |
| **Gradient Boosting** | **1.940 pts** | **0.584** | **Explains 58.4% of variance** |

> An MAE of **1.94 points** on a 0–26 scale means the model's average absolute error equals roughly the difference between a P7 and P6 finish — strong predictive accuracy for a sport with significant race-day randomness.

The remaining 41.6% unexplained variance is attributed to safety car periods, weather events, mechanical failures, and lap-1 incidents — none of which are available as pre-race features.

**Plots generated:**
- `16_regression_actual_vs_predicted.png` — actual vs. predicted scatter + residual histogram
- `17_feature_importance_gbt_regression.png` — GBT feature importances for points regression

---

### Task 3 — Grid-to-Win Probability (Statistical Analysis)

Empirical win rates computed from 1,125 race results across all grid positions:

| Grid | Races | Wins | Win Rate |
|------|-------|------|----------|
| **P1 (Pole)** | 1,136 | 481 | **42.3%** |
| P2 | 1,125 | 268 | 23.8% |
| P3 | 1,130 | 137 | 12.1% |
| P4 | 1,132 | 68 | 6.0% |
| P5 | 1,132 | 49 | 4.3% |
| P6 | 1,125 | 40 | 3.6% |
| P7–P10 | ~4,500 | 57 | ~1.3% |
| P11–P20 | ~10,000 | 18 | ~0.2% |

> Pole position alone accounts for **42.3% of all race wins**. Combined, grid positions 1–3 account for **78.3%** of victories. Starting outside the top 6 drops win probability to under 4%.

**Plot generated:** `18_grid_win_probability.png`

---

## 🗂️ Project Structure

```
F1_Analysis/
├── 01_data_cleaning.py          # ETL: load, clean, merge, export
├── 02_eda_dashboards.py         # 12 EDA plots with F1 dark theme
├── 03_predictive_analysis.py    # 3 ML tasks, 6 output plots
├── run_all.py                   # Run full pipeline with one command
├── .gitignore
├── README.md
├── data/                        # Generated by script 01 (git-ignored)
│   ├── master_results.csv       # 26,759 rows — unified race table
│   ├── qualifying_race.csv      # Qualifying + race outcome join
│   ├── pit_stops_clean.csv      # 10,854 validated pit stop events
│   ├── lap_times_clean.csv      # 588,455 validated lap times
│   ├── circuits_clean.csv
│   └── drivers_clean.csv
└── outputs/plots/               # 18 PNGs at 150 dpi (git-ignored)
```

---

## 🚀 Reproducing the Results

### Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Tested on **Python 3.12**, **pandas 2.2**, **scikit-learn 1.4**, **seaborn 0.13**.

### Run

```bash
# Full pipeline — all three scripts in order
python run_all.py

# Or individually
python 01_data_cleaning.py      # ~5 seconds
python 02_eda_dashboards.py     # ~30 seconds
python 03_predictive_analysis.py  # ~3–5 minutes (GBT training)
```

> Update `RAW_PATH` in `01_data_cleaning.py` to point to your local Ergast CSV folder.

---

## 🔑 Key Findings

| Finding | Evidence |
|---------|----------|
| Pole position is the single most decisive factor in F1 | 42.3% win rate vs. 23.8% from P2 — an 18-point gap |
| Driver current form outweighs team identity in the ML model | `driver_avg_pts_rolling` is Feature #1 in both Random Forest and Gradient Boosting |
| Mercedes 2014–2021 is the most dominant run in the dataset | Largest cumulative constructor points gap over any 8-season span |
| Engine reliability improved ~60% post-2014 hybrid regulations | Engine DNFs visible in `10_dnf_reasons.png` drop sharply after 2014 |
| Gradient Boosting reduces MAE by 8.3% vs. Ridge on points prediction | 1.940 vs. 2.117 — non-linearity in F1 scoring system benefits tree models |
| Qualifying correlation with race finish: r = 0.71 | `08_qualifying_vs_race.png` hexbin — strong but far from deterministic |

---

## 🛠️ Tech Stack

| Category | Library / Tool |
|----------|----------------|
| Data wrangling | `pandas 2.x`, `numpy 1.x` |
| Visualization | `matplotlib 3.x`, `seaborn 0.13` |
| Machine Learning | `scikit-learn` — `RandomForestClassifier`, `GradientBoostingClassifier`, `GradientBoostingRegressor`, `LogisticRegression`, `Ridge` |
| Evaluation | `roc_auc_score`, `ConfusionMatrixDisplay`, `cross_val_score` (StratifiedKFold, k=5), `mean_absolute_error`, `r2_score` |
| Language | Python 3.12 |
| Version control | Git |

---

## 📄 License

MIT — free to use, adapt, and redistribute with attribution.

---

## 👤 Author

**João Vitor** — Data Science & Machine Learning  
[GitHub @vitorjoaom](https://github.com/vitorjoaom)

> *Built as a portfolio project demonstrating production-grade data science skills: data pipeline design, statistical thinking, visual storytelling, and supervised ML with rigorous train/test methodology.*
