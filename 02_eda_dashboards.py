"""
F1 Exploratory Data Analysis & Dashboards
==========================================
Generates 12 publication-quality plots saved to outputs/plots/.
Run 01_data_cleaning.py first to produce the cleaned CSVs.
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

DATA_PATH = r"D:\João Vitor\Documents\Programas\F1_Analysis\data"
PLOT_PATH = r"D:\João Vitor\Documents\Programas\F1_Analysis\outputs\plots"
os.makedirs(PLOT_PATH, exist_ok=True)

# ── palette & style ───────────────────────────────────────────────────────────

F1_RED   = "#E8002D"
F1_BLACK = "#15151E"
F1_GRAY  = "#38383F"
F1_GOLD  = "#FFD700"

PALETTE = [F1_RED, "#1E90FF", "#32CD32", "#FF8C00",
           "#9400D3", "#00CED1", "#FF69B4", "#8B4513",
           "#ADFF2F", "#FF4500"]

sns.set_theme(style="darkgrid", palette=PALETTE, font="DejaVu Sans")
plt.rcParams.update({
    "figure.facecolor": F1_BLACK,
    "axes.facecolor":   "#1e1e2e",
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  "white",
    "xtick.color":      "#ccc",
    "ytick.color":      "#ccc",
    "text.color":       "white",
    "grid.color":       "#333",
    "grid.linewidth":   0.6,
    "axes.titlesize":   15,
    "axes.titleweight": "bold",
    "axes.titlepad":    12,
})


def save(fig, name: str) -> None:
    path = os.path.join(PLOT_PATH, name)
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"  [saved] {name}")
    plt.close(fig)


# ── load data ─────────────────────────────────────────────────────────────────

print("Loading cleaned data …")
master    = pd.read_csv(os.path.join(DATA_PATH, "master_results.csv"), low_memory=False)
pit       = pd.read_csv(os.path.join(DATA_PATH, "pit_stops_clean.csv"))
laps      = pd.read_csv(os.path.join(DATA_PATH, "lap_times_clean.csv"))
qual_race = pd.read_csv(os.path.join(DATA_PATH, "qualifying_race.csv"))
circuits  = pd.read_csv(os.path.join(DATA_PATH, "circuits_clean.csv"))

master["year"] = master["year"].astype(int)
print(f"  master: {len(master):,} rows  |  years: {master.year.min()}–{master.year.max()}")

# ── 01 — All-time driver points ───────────────────────────────────────────────

print("\n[01] All-time driver points …")

driver_pts = (
    master.groupby("full_name")["points"]
    .sum()
    .sort_values(ascending=False)
    .head(15)
    .reset_index()
)

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(driver_pts["full_name"][::-1], driver_pts["points"][::-1],
               color=[F1_RED if i == len(driver_pts) - 1 else "#444"
                      for i in range(len(driver_pts))])
bars[-1].set_color(F1_GOLD)

for bar, pts in zip(bars, driver_pts["points"][::-1]):
    ax.text(bar.get_width() + 15, bar.get_y() + bar.get_height() / 2,
            f"{int(pts):,}", va="center", fontsize=9, color="white")

ax.set_xlabel("Total Championship Points", color="white", fontsize=11)
ax.set_title("🏆 All-Time F1 Driver Points Leaders (2009–present)", color="white")
ax.set_facecolor("#1e1e2e")
fig.patch.set_facecolor(F1_BLACK)
ax.tick_params(colors="white")
ax.spines[:].set_color("#444")
fig.tight_layout()
save(fig, "01_alltime_driver_points.png")

# ── 02 — Top constructors by wins ─────────────────────────────────────────────

print("[02] Constructor wins …")

cons_wins = (
    master[master["winner"]]
    .groupby("constructor_name")
    .size()
    .sort_values(ascending=False)
    .head(12)
    .reset_index(name="wins")
)

fig, ax = plt.subplots(figsize=(12, 5))
colors = [PALETTE[i % len(PALETTE)] for i in range(len(cons_wins))]
ax.bar(cons_wins["constructor_name"], cons_wins["wins"], color=colors, edgecolor="#222", linewidth=0.5)
ax.set_xlabel("Constructor", fontsize=11)
ax.set_ylabel("Race Wins", fontsize=11)
ax.set_title("Constructor Race Wins (All-Time Top 12)", color="white")
plt.xticks(rotation=35, ha="right")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}",
                (p.get_x() + p.get_width() / 2, p.get_height() + 0.5),
                ha="center", fontsize=9, color="white")
fig.tight_layout()
save(fig, "02_constructor_wins.png")

# ── 03 — Dominant teams over decades ─────────────────────────────────────────

print("[03] Team dominance over time …")

top_teams = cons_wins["constructor_name"].head(6).tolist()
team_year = (
    master[master["constructor_name"].isin(top_teams)]
    .groupby(["year", "constructor_name"])["points"]
    .sum()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(14, 6))
for i, team in enumerate(top_teams):
    d = team_year[team_year["constructor_name"] == team]
    ax.plot(d["year"], d["points"], marker="o", markersize=4,
            linewidth=2, color=PALETTE[i], label=team)

ax.set_xlabel("Season", fontsize=11)
ax.set_ylabel("Total Points", fontsize=11)
ax.set_title("Constructor Points Per Season — Top 6 Teams", color="white")
ax.legend(fontsize=9, framealpha=0.3, facecolor="#222")
ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
fig.tight_layout()
save(fig, "03_team_dominance_timeline.png")

# ── 04 — Grid vs Finish Position heatmap ─────────────────────────────────────

print("[04] Grid vs finish position …")

gf = (
    master[master["grid"].between(1, 20) & master["positionOrder"].between(1, 20)]
    .groupby(["grid", "positionOrder"])
    .size()
    .reset_index(name="count")
    .pivot(index="grid", columns="positionOrder", values="count")
    .fillna(0)
)

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(gf, cmap="YlOrRd", ax=ax, linewidths=0.2, linecolor="#111",
            cbar_kws={"label": "Number of Races"})
ax.set_title("Grid Position vs. Finishing Position", color="white")
ax.set_xlabel("Finishing Position", fontsize=11)
ax.set_ylabel("Grid (Starting) Position", fontsize=11)
ax.tick_params(colors="white")
fig.tight_layout()
save(fig, "04_grid_vs_finish_heatmap.png")

# ── 05 — Pit stop duration distribution ──────────────────────────────────────

print("[05] Pit stop durations …")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# violin
sns.violinplot(y=pit["duration"], ax=axes[0], color=F1_RED, inner="quartile")
axes[0].set_title("Pit Stop Duration Distribution", color="white")
axes[0].set_ylabel("Duration (seconds)", fontsize=11)

# top circuits by avg pit time
avg_pit = (
    pit.merge(
        pd.read_csv(os.path.join(DATA_PATH, "master_results.csv"),
                    usecols=["raceId", "circuit_name"]).drop_duplicates(),
        on="raceId", how="left"
    )
    .groupby("circuit_name")["duration"]
    .agg(["mean", "count"])
    .query("count >= 50")
    .sort_values("mean")
    .head(10)
    .reset_index()
)

axes[1].barh(avg_pit["circuit_name"], avg_pit["mean"], color="#1E90FF", edgecolor="#222")
axes[1].set_title("Fastest Average Pit Stop by Circuit\n(≥50 stops)", color="white")
axes[1].set_xlabel("Avg Duration (sec)", fontsize=11)

for ax in axes:
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444")

fig.tight_layout()
save(fig, "05_pit_stop_analysis.png")

# ── 06 — Driver nationality ───────────────────────────────────────────────────

print("[06] Driver nationalities …")

nat = (
    master.drop_duplicates("driverId")["nationality_driver"]
    .value_counts()
    .head(12)
    .reset_index()
)
nat.columns = ["nationality", "drivers"]

fig, ax = plt.subplots(figsize=(11, 5))
colors = [PALETTE[i % len(PALETTE)] for i in range(len(nat))]
ax.bar(nat["nationality"], nat["drivers"], color=colors, edgecolor="#222")
ax.set_title("Driver Nationalities in F1 (Top 12)", color="white")
ax.set_xlabel("Nationality", fontsize=11)
ax.set_ylabel("Number of Drivers", fontsize=11)
plt.xticks(rotation=30, ha="right")
for p in ax.patches:
    ax.annotate(str(int(p.get_height())),
                (p.get_x() + p.get_width() / 2, p.get_height() + 0.2),
                ha="center", fontsize=9, color="white")
fig.tight_layout()
save(fig, "06_driver_nationalities.png")

# ── 07 — Points progression of top drivers in recent seasons ─────────────────

print("[07] Season points progression …")

SEASONS = [2021, 2022, 2023]
for season in SEASONS:
    season_data = master[master["year"] == season].copy()
    if season_data.empty:
        continue

    # cumulative points per driver over rounds
    season_data = season_data.sort_values("round")
    top_drivers = (
        season_data.groupby("full_name")["points"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, driver in enumerate(top_drivers):
        d = season_data[season_data["full_name"] == driver].sort_values("round")
        cumpts = d.set_index("round")["points"].cumsum()
        ax.plot(cumpts.index, cumpts.values, marker="o", markersize=4,
                linewidth=2.5, color=PALETTE[i], label=driver)

    ax.set_title(f"{season} F1 Season — Cumulative Points (Top 5 Drivers)", color="white")
    ax.set_xlabel("Race Round", fontsize=11)
    ax.set_ylabel("Cumulative Points", fontsize=11)
    ax.legend(fontsize=9, framealpha=0.3, facecolor="#222")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    fig.tight_layout()
    save(fig, f"07_season_{season}_points_progression.png")

# ── 08 — Qualifying vs race position scatter ──────────────────────────────────

print("[08] Qualifying vs race position …")

qr = qual_race[
    qual_race["quali_position"].between(1, 20) &
    qual_race["positionOrder"].between(1, 20)
].copy()

fig, ax = plt.subplots(figsize=(8, 8))
hb = ax.hexbin(qr["quali_position"], qr["positionOrder"],
               gridsize=18, cmap="YlOrRd", mincnt=1)
plt.colorbar(hb, ax=ax, label="Race count")
ax.plot([1, 20], [1, 20], "--", color=F1_GOLD, linewidth=1.5, label="Perfect conversion")
ax.set_xlabel("Qualifying Position", fontsize=11)
ax.set_ylabel("Race Finishing Position", fontsize=11)
ax.set_title("Qualifying vs. Race Position\n(hexbin density)", color="white")
ax.legend(fontsize=9)
fig.tight_layout()
save(fig, "08_qualifying_vs_race.png")

# ── 09 — Fastest lap speed by year ───────────────────────────────────────────

print("[09] Fastest lap speed trend …")

speed = (
    master.dropna(subset=["fastestLapSpeed"])
    .groupby("year")["fastestLapSpeed"]
    .agg(["max", "mean"])
    .reset_index()
)

fig, ax = plt.subplots(figsize=(13, 5))
ax.fill_between(speed["year"], speed["mean"], speed["max"],
                alpha=0.3, color=F1_RED, label="Mean–Max band")
ax.plot(speed["year"], speed["max"],  color=F1_RED,   lw=2,   label="Max fastest lap speed")
ax.plot(speed["year"], speed["mean"], color="#1E90FF", lw=2,   label="Avg fastest lap speed")
ax.set_xlabel("Season", fontsize=11)
ax.set_ylabel("Speed (km/h)", fontsize=11)
ax.set_title("Fastest Lap Speeds Over the Years", color="white")
ax.legend(fontsize=10, framealpha=0.3, facecolor="#222")
ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
fig.tight_layout()
save(fig, "09_fastest_lap_speed_trend.png")

# ── 10 — Status breakdown (DNF reasons) ──────────────────────────────────────

print("[10] DNF status breakdown …")

dnf = (
    master[~master["finished"]]
    .groupby("status_name")
    .size()
    .sort_values(ascending=False)
    .head(12)
    .reset_index(name="count")
)

fig, ax = plt.subplots(figsize=(11, 5))
colors = [PALETTE[i % len(PALETTE)] for i in range(len(dnf))]
ax.barh(dnf["status_name"][::-1], dnf["count"][::-1], color=colors[::-1])
ax.set_title("Most Common Race Retirement Reasons (DNF)", color="white")
ax.set_xlabel("Number of Occurrences", fontsize=11)
for bar, val in zip(ax.patches, dnf["count"][::-1]):
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2,
            f"{int(val):,}", va="center", fontsize=9, color="white")
fig.tight_layout()
save(fig, "10_dnf_reasons.png")

# ── 11 — Lap time distribution by top circuits ────────────────────────────────

print("[11] Lap time distribution by circuit …")

lap_circ = laps.merge(
    master[["raceId", "circuit_name"]].drop_duplicates(),
    on="raceId", how="left"
)

top_circuits = (
    lap_circ["circuit_name"].value_counts().head(8).index.tolist()
)
lap_filt = lap_circ[lap_circ["circuit_name"].isin(top_circuits)].copy()
lap_filt["lap_sec"] = lap_filt["milliseconds"] / 1000

fig, ax = plt.subplots(figsize=(14, 6))
sns.boxplot(
    data=lap_filt, x="circuit_name", y="lap_sec",
    palette=PALETTE[:8], ax=ax,
    flierprops=dict(marker=".", color=F1_RED, alpha=0.2, markersize=2)
)
ax.set_title("Lap Time Distribution — Top 8 Most-Raced Circuits", color="white")
ax.set_xlabel("Circuit", fontsize=11)
ax.set_ylabel("Lap Time (seconds)", fontsize=11)
plt.xticks(rotation=30, ha="right")
fig.tight_layout()
save(fig, "11_lap_time_by_circuit.png")

# ── 12 — Constructor nationality world map (bubble chart via scatter) ─────────

print("[12] Circuit world map …")

fig, ax = plt.subplots(figsize=(16, 8))
circuits_m = pd.read_csv(os.path.join(DATA_PATH, "circuits_clean.csv"))
race_counts = master.groupby("circuitId").size().reset_index(name="race_count")
circuits_m = circuits_m.merge(race_counts, on="circuitId", how="left").fillna(0)

sc = ax.scatter(
    circuits_m["lng"], circuits_m["lat"],
    s=circuits_m["race_count"] * 1.5 + 10,
    c=circuits_m["race_count"], cmap="YlOrRd",
    edgecolors="#111", linewidths=0.4, alpha=0.9
)
plt.colorbar(sc, ax=ax, label="Races held")
for _, row in circuits_m.iterrows():
    if row["race_count"] > 60:
        ax.annotate(row["circuit_name"].split(" ")[0],
                    (row["lng"], row["lat"]),
                    textcoords="offset points", xytext=(5, 5),
                    fontsize=7, color="white")

ax.set_facecolor("#0d1117")
ax.set_xlabel("Longitude", fontsize=11)
ax.set_ylabel("Latitude", fontsize=11)
ax.set_title("F1 Circuits Around the World\n(bubble size = number of races)", color="white")
fig.tight_layout()
save(fig, "12_circuits_world_map.png")

print("\n[DONE] All 12 dashboards generated -> outputs/plots/")
