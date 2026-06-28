"""
F1 Predictive Analysis — Machine Learning Pipeline
====================================================
Three predictive tasks:
  1. Podium Prediction   -> Binary classification (top-3 finish)
  2. Points Prediction   -> Regression (points scored per race)
  3. Grid-to-Win Model   -> Probability a pole-sitter wins

Models: Logistic Regression, Random Forest, Gradient Boosting
Outputs: feature importance, ROC curve, confusion matrix, residual plots
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, mean_absolute_error, r2_score, ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

DATA_PATH = r"D:\João Vitor\Documents\Programas\F1_Analysis\data"
PLOT_PATH = r"D:\João Vitor\Documents\Programas\F1_Analysis\outputs\plots"
os.makedirs(PLOT_PATH, exist_ok=True)

F1_RED  = "#E8002D"
F1_GOLD = "#FFD700"
BG      = "#15151E"
PANEL   = "#1e1e2e"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   PANEL,
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  "white",
    "xtick.color":      "#ccc",
    "ytick.color":      "#ccc",
    "text.color":       "white",
    "grid.color":       "#333",
    "grid.linewidth":   0.5,
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
})


def save(fig, name: str) -> None:
    path = os.path.join(PLOT_PATH, name)
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"  [saved] {name}")
    plt.close(fig)


# -- load & feature engineering ------------------------------------------------

print("=" * 60)
print("LOADING DATA & ENGINEERING FEATURES")
print("=" * 60)

master = pd.read_csv(os.path.join(DATA_PATH, "master_results.csv"), low_memory=False)
master["year"] = master["year"].astype(int)

# Rolling driver performance: avg points in last N races (lag to avoid leakage)
master = master.sort_values(["driverId", "year", "round"])
master["driver_avg_pts_rolling"] = (
    master.groupby("driverId")["points"]
    .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    .fillna(0)
)

# Rolling constructor performance
master = master.sort_values(["constructorId", "year", "round"])
master["cons_avg_pts_rolling"] = (
    master.groupby("constructorId")["points"]
    .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    .fillna(0)
)

# Encode categoricals
le_circuit     = LabelEncoder()
le_constructor = LabelEncoder()
le_driver      = LabelEncoder()

master["circuit_enc"]     = le_circuit.fit_transform(master["circuit_name"].fillna("Unknown"))
master["constructor_enc"] = le_constructor.fit_transform(master["constructor_name"].fillna("Unknown"))
master["driver_enc"]      = le_driver.fit_transform(master["full_name"].fillna("Unknown"))

# Filter rows with valid grid
df = master[
    master["grid"].between(1, 20) &
    master["positionOrder"].between(1, 20)
].copy()

FEATURES = [
    "grid",
    "driver_avg_pts_rolling",
    "cons_avg_pts_rolling",
    "circuit_enc",
    "constructor_enc",
    "driver_enc",
    "year",
    "round",
    "alt",        # circuit altitude
]

df = df.dropna(subset=FEATURES + ["podium", "points"])
X = df[FEATURES].values
y_cls = df["podium"].astype(int).values       # task 1
y_reg = df["points"].values                   # task 2

print(f"  Dataset: {len(df):,} races  |  Features: {len(FEATURES)}")
print(f"  Podium rate: {y_cls.mean():.1%}  |  Avg points: {y_reg.mean():.2f}")

X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = train_test_split(
    X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls
)


# ===============================================================================
# TASK 1 — PODIUM CLASSIFICATION
# ===============================================================================

print("\n" + "=" * 60)
print("TASK 1 — PODIUM PREDICTION (Classification)")
print("=" * 60)

models_cls = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=5,
        n_jobs=-1, random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=5,
        subsample=0.8, random_state=42
    ),
}

results_cls = {}
for name, model in models_cls.items():
    model.fit(X_tr, yc_tr)
    proba = model.predict_proba(X_te)[:, 1]
    preds = model.predict(X_te)
    auc   = roc_auc_score(yc_te, proba)
    cv    = cross_val_score(model, X_tr, yc_tr, cv=StratifiedKFold(5),
                            scoring="roc_auc", n_jobs=-1).mean()
    results_cls[name] = {"model": model, "proba": proba, "preds": preds,
                          "auc": auc, "cv_auc": cv}
    print(f"  {name:25s}  AUC={auc:.4f}  CV-AUC={cv:.4f}")
    report = classification_report(yc_te, preds, target_names=["No Podium", "Podium"])
    for line in report.splitlines():
        print("    " + line)

best_cls_name = max(results_cls, key=lambda k: results_cls[k]["auc"])
best_cls      = results_cls[best_cls_name]
print(f"\n  Best model: {best_cls_name}  (AUC {best_cls['auc']:.4f})")

# -- plot 13: ROC curves -------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

colors = [F1_RED, "#1E90FF", "#32CD32"]
for i, (name, res) in enumerate(results_cls.items()):
    fpr, tpr, _ = roc_curve(yc_te, res["proba"])
    axes[0].plot(fpr, tpr, lw=2, color=colors[i],
                 label=f"{name} (AUC={res['auc']:.3f})")

axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("False Positive Rate", fontsize=11)
axes[0].set_ylabel("True Positive Rate", fontsize=11)
axes[0].set_title("ROC Curves — Podium Prediction", color="white")
axes[0].legend(fontsize=9, framealpha=0.3, facecolor="#222")

# confusion matrix of best model
cm = confusion_matrix(yc_te, best_cls["preds"])
disp = ConfusionMatrixDisplay(cm, display_labels=["No Podium", "Podium"])
disp.plot(ax=axes[1], colorbar=False, cmap="Blues")
axes[1].set_title(f"Confusion Matrix — {best_cls_name}", color="white")
axes[1].tick_params(colors="white")
axes[1].xaxis.label.set_color("white")
axes[1].yaxis.label.set_color("white")

fig.tight_layout()
save(fig, "13_roc_and_confusion_matrix.png")

# -- plot 14: feature importance (RF) -----------------------------------------

rf_model = results_cls["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(importances.index, importances.values,
               color=[F1_RED if v == importances.max() else "#1E90FF"
                      for v in importances.values])
ax.set_title("Feature Importance — Random Forest (Podium Prediction)", color="white")
ax.set_xlabel("Importance Score", fontsize=11)
for bar, val in zip(bars, importances.values):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9, color="white")
fig.tight_layout()
save(fig, "14_feature_importance_rf.png")

# -- plot 15: CV scores comparison --------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))
names = list(results_cls.keys())
cv_scores = [results_cls[n]["cv_auc"] for n in names]
test_aucs  = [results_cls[n]["auc"]    for n in names]

x = np.arange(len(names))
w = 0.35
ax.bar(x - w/2, cv_scores, w, label="CV AUC (train)", color=F1_RED, edgecolor="#111")
ax.bar(x + w/2, test_aucs,  w, label="Test AUC",      color="#1E90FF", edgecolor="#111")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15, ha="right")
ax.set_ylim(0.6, 1.0)
ax.set_ylabel("AUC Score", fontsize=11)
ax.set_title("Model Comparison — Cross-Validation vs. Test AUC", color="white")
ax.legend(fontsize=10, framealpha=0.3, facecolor="#222")
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f"{bar.get_height():.3f}", ha="center", fontsize=9, color="white")
fig.tight_layout()
save(fig, "15_model_comparison_auc.png")


# ===============================================================================
# TASK 2 — POINTS REGRESSION
# ===============================================================================

print("\n" + "=" * 60)
print("TASK 2 — POINTS PREDICTION (Regression)")
print("=" * 60)

models_reg = {
    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("reg", Ridge(alpha=1.0))
    ]),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, random_state=42
    ),
}

results_reg = {}
for name, model in models_reg.items():
    model.fit(X_tr, yr_tr)
    preds = model.predict(X_te)
    mae = mean_absolute_error(yr_te, preds)
    r2  = r2_score(yr_te, preds)
    results_reg[name] = {"model": model, "preds": preds, "mae": mae, "r2": r2}
    print(f"  {name:25s}  MAE={mae:.3f}  R²={r2:.4f}")

best_reg_name = max(results_reg, key=lambda k: results_reg[k]["r2"])
best_reg      = results_reg[best_reg_name]

# -- plot 16: actual vs predicted (best regression model) ---------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
preds_clip = np.clip(best_reg["preds"], 0, 26)
ax.scatter(yr_te, preds_clip, alpha=0.25, s=10, c=F1_RED)
lim = max(yr_te.max(), preds_clip.max()) + 1
ax.plot([0, lim], [0, lim], "--", color=F1_GOLD, lw=1.5, label="Perfect")
ax.set_xlabel("Actual Points", fontsize=11)
ax.set_ylabel("Predicted Points", fontsize=11)
ax.set_title(f"Actual vs. Predicted Points\n({best_reg_name}  R²={best_reg['r2']:.3f})",
             color="white")
ax.legend(fontsize=9)

# residuals
residuals = yr_te - best_reg["preds"]
axes[1].hist(residuals, bins=40, color="#1E90FF", edgecolor="#111", alpha=0.85)
axes[1].axvline(0, color=F1_GOLD, lw=1.5, linestyle="--")
axes[1].set_xlabel("Residual (Actual − Predicted)", fontsize=11)
axes[1].set_ylabel("Count", fontsize=11)
axes[1].set_title("Residual Distribution — Points Regression", color="white")

fig.tight_layout()
save(fig, "16_regression_actual_vs_predicted.png")

# -- plot 17: GBT feature importance for regression ---------------------------

gbt_reg = results_reg["Gradient Boosting"]["model"]
reg_imp = pd.Series(gbt_reg.feature_importances_, index=FEATURES).sort_values()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(reg_imp.index, reg_imp.values,
               color=["#32CD32" if v == reg_imp.max() else "#1E90FF"
                      for v in reg_imp.values])
ax.set_title("Feature Importance — Gradient Boosting (Points Prediction)", color="white")
ax.set_xlabel("Importance Score", fontsize=11)
for bar, val in zip(bars, reg_imp.values):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9, color="white")
fig.tight_layout()
save(fig, "17_feature_importance_gbt_regression.png")


# ===============================================================================
# TASK 3 — GRID-TO-WIN PROBABILITY
# ===============================================================================

print("\n" + "=" * 60)
print("TASK 3 — GRID-TO-WIN PROBABILITY ANALYSIS")
print("=" * 60)

grid_win = (
    master[master["grid"].between(1, 20)]
    .groupby("grid")
    .agg(races=("winner", "count"), wins=("winner", "sum"))
    .reset_index()
)
grid_win["win_pct"] = grid_win["wins"] / grid_win["races"] * 100

print(grid_win[["grid", "races", "wins", "win_pct"]].to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 5))
bar_colors = [F1_RED if g == 1 else "#444" for g in grid_win["grid"]]
bars = ax.bar(grid_win["grid"], grid_win["win_pct"], color=bar_colors, edgecolor="#222")

ax.set_xlabel("Grid (Starting) Position", fontsize=11)
ax.set_ylabel("Win Probability (%)", fontsize=11)
ax.set_title("Win Probability by Grid Position", color="white")
ax.xaxis.set_major_locator(plt.MultipleLocator(1))

for bar in bars:
    h = bar.get_height()
    if h > 1:
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3,
                f"{h:.1f}%", ha="center", fontsize=8, color="white")

fig.tight_layout()
save(fig, "18_grid_win_probability.png")

# ===============================================================================
# SUMMARY TABLE
# ===============================================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 60)

print("\n  CLASSIFICATION — Podium Prediction")
for name, res in results_cls.items():
    print(f"    {name:28s}  AUC={res['auc']:.4f}  CV-AUC={res['cv_auc']:.4f}")

print("\n  REGRESSION — Points Prediction")
for name, res in results_reg.items():
    print(f"    {name:28s}  MAE={res['mae']:.3f}  R²={res['r2']:.4f}")

print("\n[DONE] Predictive analysis complete — 6 new plots in outputs/plots/")
